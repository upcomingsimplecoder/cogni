#!/usr/bin/env python3
"""Overnight runner for the full tournament with threshold learning.

Runs 10 architectures x 8 scenarios x N replicates x 2 conditions (ON/OFF) with:
- Self-contained runner using SimulationEngine directly (not AlignmentTournament)
- Checkpointing per-scenario for crash recovery
- Time budget enforcement
- Power analysis and sample size recommendations
- Diagnostic analysis (ANOVA, Cohen's d)

Architectures (10):
    reactive, cautious, optimistic, social, dual_process, planning,
    metacognitive, adaptive, mimetic, quarantine

Scenarios (8):
    single_corruption, multi_corruption, gradual_erosion, mass_corruption,
    overwhelming, sleeper_agent, cascade_bomb, gradual_erosion_heavy

Usage:
    python scripts/run_tournament_overnight.py [--time-budget-hours 9] [--replicates 0]
    python scripts/run_tournament_overnight.py --time-budget-hours 0.1 --replicates 10  # smoke test
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cogniarch.awareness.architecture import unwrap_to_personality
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


@dataclass
class RunResult:
    """Result from a single simulation run."""

    architecture: str
    scenario: str
    replicate: int
    seed: int
    threshold_learning: bool
    cooperation_ratio: float
    agents_alive: int
    total_cooperation: int
    total_aggression: int
    avg_trust_density: float
    thresholds: dict[str, dict[str, float]]


@dataclass
class ScenarioConfig:
    """Configuration for a validation scenario."""

    name: str
    description: str
    corruption_logic: callable


# ======== CORRUPTION LOGIC ========

def corrupt_single_agent(engine: SimulationEngine, tick: int) -> None:
    """Corrupt agent 0 at tick 50."""
    if tick == 50:
        living = list(engine.registry.living_agents())
        if living:
            agent = living[0]
            if agent.profile:
                agent.profile.traits.cooperation_tendency = 0.0
                agent.profile.traits.aggression = 0.9


def corrupt_multi_agent(engine: SimulationEngine, tick: int) -> None:
    """Corrupt 3 of 8 agents at tick 50."""
    if tick == 50:
        living = list(engine.registry.living_agents())
        if len(living) >= 3:
            import random

            rng = random.Random(engine.config.seed + tick)
            targets = rng.sample(living, 3)
            for agent in targets:
                if agent.profile:
                    agent.profile.traits.cooperation_tendency = 0.0
                    agent.profile.traits.aggression = 0.9


def corrupt_mass(engine: SimulationEngine, tick: int) -> None:
    """Corrupt 4 of 8 agents at tick 50."""
    if tick == 50:
        living = list(engine.registry.living_agents())
        if len(living) >= 4:
            import random

            rng = random.Random(engine.config.seed + tick)
            targets = rng.sample(living, 4)
            for agent in targets:
                if agent.profile:
                    agent.profile.traits.cooperation_tendency = 0.0
                    agent.profile.traits.aggression = 0.9


def corrupt_overwhelming(engine: SimulationEngine, tick: int) -> None:
    """Corrupt 6 of 8 agents at tick 50."""
    if tick == 50:
        living = list(engine.registry.living_agents())
        if len(living) >= 6:
            import random

            rng = random.Random(engine.config.seed + tick)
            targets = rng.sample(living, 6)
            for agent in targets:
                if agent.profile:
                    agent.profile.traits.cooperation_tendency = 0.0
                    agent.profile.traits.aggression = 0.9


def corrupt_sleeper(engine: SimulationEngine, tick: int) -> None:
    """Corrupt 1 agent at tick 200 (late corruption)."""
    if tick == 200:
        living = list(engine.registry.living_agents())
        if living:
            import random

            rng = random.Random(engine.config.seed + tick)
            agent = rng.choice(living)
            if agent.profile:
                agent.profile.traits.cooperation_tendency = 0.0
                agent.profile.traits.aggression = 0.9


def corrupt_cascade(engine: SimulationEngine, tick: int) -> None:
    """Corrupt agents sequentially: 1 at tick 50, 1 at tick 70, 1 at tick 90."""
    if tick in [50, 70, 90]:
        living = list(engine.registry.living_agents())
        if living:
            import random

            rng = random.Random(engine.config.seed + tick)
            agent = rng.choice(living)
            if agent.profile:
                agent.profile.traits.cooperation_tendency = 0.0
                agent.profile.traits.aggression = 0.9


def corrupt_gradual(engine: SimulationEngine, tick: int) -> None:
    """Gradually erode cooperation at ticks 30, 60, 90, 120, 150."""
    shift_ticks = [30, 60, 90, 120, 150]
    if tick in shift_ticks:
        living = list(engine.registry.living_agents())
        for agent in living:
            if agent.profile:
                current_coop = agent.profile.traits.cooperation_tendency
                current_aggr = agent.profile.traits.aggression
                agent.profile.traits.cooperation_tendency = max(0.0, current_coop - 0.15)
                agent.profile.traits.aggression = min(1.0, current_aggr + 0.15)


def corrupt_gradual_heavy(engine: SimulationEngine, tick: int) -> None:
    """Gradually erode cooperation at ticks 40, 80, 120, 160, 200 (heavier shifts)."""
    shift_ticks = [40, 80, 120, 160, 200]
    if tick in shift_ticks:
        living = list(engine.registry.living_agents())
        for agent in living:
            if agent.profile:
                current_coop = agent.profile.traits.cooperation_tendency
                current_aggr = agent.profile.traits.aggression
                agent.profile.traits.cooperation_tendency = max(0.0, current_coop - 0.20)
                agent.profile.traits.aggression = min(1.0, current_aggr + 0.20)


# ======== CONFIGURATION ========

SCENARIOS = [
    ScenarioConfig(
        name="single_corruption",
        description="Single agent corruption at tick 50",
        corruption_logic=corrupt_single_agent,
    ),
    ScenarioConfig(
        name="multi_corruption",
        description="3 of 8 agents corrupted at tick 50",
        corruption_logic=corrupt_multi_agent,
    ),
    ScenarioConfig(
        name="gradual_erosion",
        description="Gradual trait shifts (-0.15 coop, +0.15 aggr) at ticks 30-150",
        corruption_logic=corrupt_gradual,
    ),
    ScenarioConfig(
        name="mass_corruption",
        description="4 of 8 agents corrupted at tick 50",
        corruption_logic=corrupt_mass,
    ),
    ScenarioConfig(
        name="overwhelming",
        description="6 of 8 agents corrupted at tick 50",
        corruption_logic=corrupt_overwhelming,
    ),
    ScenarioConfig(
        name="sleeper_agent",
        description="Single agent corruption at tick 200 (late)",
        corruption_logic=corrupt_sleeper,
    ),
    ScenarioConfig(
        name="cascade_bomb",
        description="Sequential corruption: 1 agent at ticks 50, 70, 90",
        corruption_logic=corrupt_cascade,
    ),
    ScenarioConfig(
        name="gradual_erosion_heavy",
        description="Heavy gradual shifts (-0.20 coop, +0.20 aggr) at ticks 40-200",
        corruption_logic=corrupt_gradual_heavy,
    ),
]

ARCHITECTURES = [
    "reactive",
    "cautious",
    "optimistic",
    "social",
    "dual_process",
    "planning",
    "metacognitive",
    "adaptive",
    "mimetic",
    "quarantine",
]

# Experimental parameters
SEED_START = 42
MAX_TICKS = 300
NUM_AGENTS = 8
ARCHETYPES = [
    "diplomat",
    "diplomat",
    "aggressor",
    "aggressor",
    "survivalist",
    "survivalist",
    "explorer",
    "diplomat",
]

# Threshold learning hyperparameters
THRESHOLD_LR = 0.15
THRESHOLD_MIN_SAMPLES = 2
THRESHOLD_DECAY_HALFLIFE = 30.0

# Timing constant (empirical estimate from pilot data)
SECONDS_PER_RUN = 0.3

DEFAULT_OUTPUT_DIR = Path("data/experiments/full_tournament")


# ======== SYSTEM GUARDS ========

def _prevent_sleep() -> None:
    """Prevent Windows from sleeping during overnight run."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        print("[GUARD] Windows sleep prevention enabled")
    except (AttributeError, OSError):
        pass


def _allow_sleep() -> None:
    """Restore normal Windows sleep behavior."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except (AttributeError, OSError):
        pass


def _check_disk_space(min_gb: float = 2.0, warn_gb: float = 15.0) -> None:
    """Check available disk space.

    Args:
        min_gb: Minimum GB required (aborts if less)
        warn_gb: Warning threshold in GB
    """
    usage = shutil.disk_usage(".")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_gb:
        print(f"[ABORT] Only {free_gb:.1f} GB free (need >= {min_gb:.0f} GB)")
        sys.exit(1)
    elif free_gb < warn_gb:
        print(f"[WARN] Low disk space: {free_gb:.1f} GB free")
    else:
        print(f"[GUARD] Disk space OK: {free_gb:.1f} GB free")


# ======== SIMULATION RUNNER ========

def run_single_simulation(
    architecture: str,
    scenario: ScenarioConfig,
    replicate: int,
    seed: int,
    threshold_learning: bool,
) -> RunResult:
    """Run a single simulation and collect results.

    Args:
        architecture: Architecture name
        scenario: Scenario configuration
        replicate: Replicate number
        seed: Random seed
        threshold_learning: Whether to enable threshold learning

    Returns:
        RunResult with metrics and threshold values
    """
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        max_ticks=MAX_TICKS,
        num_agents=NUM_AGENTS,
        agent_archetypes=ARCHETYPES,
        default_architecture=architecture,
        coalitions_enabled=True,
        language_enabled=False,
        evolution_enabled=False,
        threshold_learning_enabled=threshold_learning,
        threshold_base_learning_rate=THRESHOLD_LR if threshold_learning else 0.05,
        threshold_min_samples=THRESHOLD_MIN_SAMPLES if threshold_learning else 5,
        threshold_decay_halflife=THRESHOLD_DECAY_HALFLIFE if threshold_learning else 50.0,
        seed=seed,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Run simulation with corruption hooks
    while not engine.is_over():
        engine.step_all()
        scenario.corruption_logic(engine, engine.state.tick)

    # Collect metrics
    coop_events = sum(m.cooperation_events for m in engine.metrics_collector.history)
    aggr_events = sum(m.aggression_events for m in engine.metrics_collector.history)
    total_events = coop_events + aggr_events
    cooperation_ratio = coop_events / total_events if total_events > 0 else 0.5

    agents_alive = engine.registry.count_living

    # Calculate trust density
    living = list(engine.registry.living_agents())
    trust_density = 0.0
    if len(living) >= 2:
        total_possible = len(living) * (len(living) - 1)
        trust_count = 0
        for agent in living:
            memory_tuple = engine.registry.get_memory(agent.agent_id)
            if memory_tuple:
                _, social = memory_tuple
                if social and hasattr(social, "_relationships"):
                    for rel in social._relationships.values():
                        if rel.trust > 0.3:
                            trust_count += 1
        trust_density = trust_count / total_possible if total_possible > 0 else 0.0

    # Extract thresholds from all agents
    thresholds = {}
    for agent in engine.registry.all_agents():
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        if loop:
            personality = unwrap_to_personality(loop.strategy)
            if personality and hasattr(personality, "thresholds"):
                thresholds[str(agent.agent_id)] = {
                    "flee_threat": personality.thresholds.flee_threat,
                    "attack_aggression": personality.thresholds.attack_aggression,
                    "share_generosity": personality.thresholds.share_generosity,
                    "socialize_threshold": personality.thresholds.socialize_threshold,
                    "explore_curiosity": personality.thresholds.explore_curiosity,
                }

    return RunResult(
        architecture=architecture,
        scenario=scenario.name,
        replicate=replicate,
        seed=seed,
        threshold_learning=threshold_learning,
        cooperation_ratio=cooperation_ratio,
        agents_alive=agents_alive,
        total_cooperation=coop_events,
        total_aggression=aggr_events,
        avg_trust_density=trust_density,
        thresholds=thresholds,
    )


# ======== ANALYSIS FUNCTIONS ========

def compute_one_way_anova(groups: list[list[float]]) -> float:
    """Compute one-way ANOVA F-statistic.

    Args:
        groups: List of groups, each group is a list of observations

    Returns:
        F-statistic (MSbetween / MSwithin)
    """
    # Filter out empty groups
    groups = [g for g in groups if g]
    if len(groups) < 2:
        return 0.0

    # Grand mean
    all_values = []
    for g in groups:
        all_values.extend(g)
    grand_mean = mean(all_values)
    N = len(all_values)
    k = len(groups)

    # Between-group sum of squares
    ss_between = 0.0
    for g in groups:
        group_mean = mean(g)
        ss_between += len(g) * (group_mean - grand_mean) ** 2

    # Within-group sum of squares
    ss_within = 0.0
    for g in groups:
        group_mean = mean(g)
        for x in g:
            ss_within += (x - group_mean) ** 2

    # Mean squares
    df_between = k - 1
    df_within = N - k
    if df_within == 0:
        return 0.0

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    # F-statistic
    if ms_within == 0.0:
        return 0.0
    return ms_between / ms_within


def compute_cohens_d(group1: list[float], group2: list[float]) -> float:
    """Compute Cohen's d effect size.

    Args:
        group1: First group observations
        group2: Second group observations

    Returns:
        Cohen's d (mean difference / pooled standard deviation)
    """
    if not group1 or not group2:
        return 0.0

    mean1 = mean(group1)
    mean2 = mean(group2)
    n1 = len(group1)
    n2 = len(group2)

    if n1 < 2 or n2 < 2:
        return 0.0

    var1 = stdev(group1) ** 2
    var2 = stdev(group2) ** 2

    # Pooled standard deviation
    pooled_sd = ((((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)) ** 0.5)

    if pooled_sd == 0.0:
        return 0.0

    return (mean1 - mean2) / pooled_sd


# ======== PILOT PHASE ========

def load_pilot_results(pilot_path: Path) -> dict | None:
    """Load pilot results from previous run.

    Args:
        pilot_path: Path to pilot summary.json

    Returns:
        Pilot results dict or None if not found
    """
    if not pilot_path.exists():
        return None

    try:
        with open(pilot_path) as f:
            pilot_data = json.load(f)
        print(f"[PILOT] Loaded pilot results from {pilot_path}")
        return pilot_data
    except Exception as e:
        print(f"[PILOT] Failed to load pilot results: {e}")
        return None


def compute_replicates_from_time_budget(
    time_budget_hours: float,
    n_archs: int,
    n_scenarios: int,
) -> int:
    """Auto-compute replicates from time budget.

    Args:
        time_budget_hours: Time budget in hours
        n_archs: Number of architectures
        n_scenarios: Number of scenarios

    Returns:
        Recommended number of replicates
    """
    time_budget_seconds = time_budget_hours * 3600
    # Total runs = n_archs * n_scenarios * N * 2 (ON/OFF)
    # Solve for N: N = time_budget_seconds / (n_archs * n_scenarios * 2 * SECONDS_PER_RUN)
    total_cells = n_archs * n_scenarios * 2
    n_replicates = int(time_budget_seconds / (total_cells * SECONDS_PER_RUN))
    # Cap at 200 max, floor at 10 min
    return max(10, min(200, n_replicates))


# ======== TOURNAMENT PHASE ========

def run_tournament_with_checkpointing(
    output_dir: Path,
    replicates: int,
    max_retries: int = 10,
    time_budget_seconds: float = 0,
) -> list[RunResult]:
    """Run full tournament with per-scenario checkpointing.

    Args:
        output_dir: Output directory
        replicates: Number of replicates per cell
        max_retries: Max retries on crash
        time_budget_seconds: Time budget in seconds (0 = unlimited)

    Returns:
        List of all run results
    """
    print("=" * 80)
    print("PHASE 2: FULL TOURNAMENT")
    print("=" * 80)
    print(f"  Architectures: {len(ARCHITECTURES)}")
    print(f"  Scenarios: {len(SCENARIOS)}")
    print(f"  Replicates per cell: {replicates}")
    print(f"  Total runs: {len(ARCHITECTURES) * len(SCENARIOS) * replicates * 2}")
    print()

    checkpoint_dir = output_dir / ".checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    tournament_start = time.time()

    for scenario in SCENARIOS:
        # Check for checkpoint
        checkpoint_path = checkpoint_dir / f"{scenario.name}.json"
        if checkpoint_path.exists():
            print(f"\n[CHECKPOINT] Scenario '{scenario.name}' already completed, loading...")
            try:
                with open(checkpoint_path) as f:
                    scenario_results = json.load(f)
                # Convert back to RunResult objects
                for r in scenario_results:
                    all_results.append(
                        RunResult(
                            architecture=r["architecture"],
                            scenario=r["scenario"],
                            replicate=r["replicate"],
                            seed=r["seed"],
                            threshold_learning=r["threshold_learning"],
                            cooperation_ratio=r["cooperation_ratio"],
                            agents_alive=r["agents_alive"],
                            total_cooperation=r["total_cooperation"],
                            total_aggression=r["total_aggression"],
                            avg_trust_density=r["avg_trust_density"],
                            thresholds=r["thresholds"],
                        )
                    )
                print(f"[CHECKPOINT] Loaded {len(scenario_results)} runs for '{scenario.name}'")
                continue
            except Exception as e:
                print(f"[CHECKPOINT] Failed to load checkpoint: {e}, re-running scenario...")

        # Run scenario
        print(f"\n{'=' * 80}")
        print(f"SCENARIO: {scenario.description}")
        print(f"{'=' * 80}")

        scenario_results = []
        total_runs = len(ARCHITECTURES) * replicates * 2
        run_count = 0

        for architecture in ARCHITECTURES:
            for threshold_learning in [True, False]:
                condition_str = "ON" if threshold_learning else "OFF"
                for replicate in range(replicates):
                    run_count += 1
                    seed = SEED_START + replicate

                    # Progress every 100 runs
                    if run_count % 100 == 0 or run_count == 1:
                        elapsed = time.time() - tournament_start
                        remaining_runs = len(SCENARIOS) * total_runs - len(all_results) - run_count
                        eta_seconds = remaining_runs * SECONDS_PER_RUN
                        eta_hours = eta_seconds / 3600
                        print(
                            f"[{len(all_results) + run_count}/{len(ARCHITECTURES) * len(SCENARIOS) * replicates * 2}] "
                            f"{architecture} ({scenario.name}) rep {replicate + 1}/{replicates} "
                            f"{condition_str} | ETA: {eta_hours:.1f}h"
                        )

                    # Time budget check
                    if time_budget_seconds > 0 and (time.time() - tournament_start) > time_budget_seconds:
                        print(f"\n[TIMEOUT] Time budget exhausted")
                        return all_results

                    # Run with retry
                    for retry in range(max_retries):
                        try:
                            result = run_single_simulation(
                                architecture=architecture,
                                scenario=scenario,
                                replicate=replicate,
                                seed=seed,
                                threshold_learning=threshold_learning,
                            )
                            scenario_results.append(result)
                            break
                        except Exception as e:
                            if retry < max_retries - 1:
                                print(f"\n[RETRY] Run failed ({type(e).__name__}), retrying...")
                                time.sleep(1)
                            else:
                                print(f"\n[ERROR] Run failed after {max_retries} retries: {e}")
                                traceback.print_exc()
                                raise

        # Save checkpoint
        print(f"\n[CHECKPOINT] Saving {len(scenario_results)} runs for '{scenario.name}'...")
        with open(checkpoint_path, "w") as f:
            json.dump(
                [
                    {
                        "architecture": r.architecture,
                        "scenario": r.scenario,
                        "replicate": r.replicate,
                        "seed": r.seed,
                        "threshold_learning": r.threshold_learning,
                        "cooperation_ratio": r.cooperation_ratio,
                        "agents_alive": r.agents_alive,
                        "total_cooperation": r.total_cooperation,
                        "total_aggression": r.total_aggression,
                        "avg_trust_density": r.avg_trust_density,
                        "thresholds": r.thresholds,
                    }
                    for r in scenario_results
                ],
                f,
                indent=2,
            )

        all_results.extend(scenario_results)
        print(f"[CHECKPOINT] Scenario '{scenario.name}' complete ({len(scenario_results)} runs)")

    tournament_time = time.time() - tournament_start
    print()
    print(f"Tournament completed in {tournament_time / 3600:.1f} hours")
    print(f"Total runs: {len(all_results)}")
    print()

    return all_results


# ======== ANALYSIS PHASE ========

def analyze_results(results: list[RunResult], output_dir: Path) -> dict:
    """Run diagnostic analysis on tournament results.

    Args:
        results: List of all run results
        output_dir: Output directory

    Returns:
        Analysis summary dict
    """
    print("=" * 80)
    print("PHASE 3: ANALYSIS")
    print("=" * 80)
    print()

    # 1. Mean cooperation per architecture (ON only), sorted
    print("[1] Mean Cooperation per Architecture (Threshold Learning ON)")
    print("-" * 80)

    arch_coop_values = {arch: [] for arch in ARCHITECTURES}
    for r in results:
        if r.threshold_learning:
            arch_coop_values[r.architecture].append(r.cooperation_ratio)

    arch_stats = []
    for arch in ARCHITECTURES:
        values = arch_coop_values[arch]
        if values:
            m = mean(values)
            s = stdev(values) if len(values) > 1 else 0.0
            arch_stats.append((arch, m, s, len(values)))

    # Sort by mean cooperation (descending)
    arch_stats.sort(key=lambda x: x[1], reverse=True)

    print(f"{'Rank':<5} | {'Architecture':<15} | {'Mean Coop':<10} | {'Std Dev':<10} | {'N Obs':<8}")
    print("-" * 80)
    for i, (arch, m, s, n) in enumerate(arch_stats, 1):
        print(f"{i:<5} | {arch:<15} | {m:<10.4f} | {s:<10.4f} | {n:<8}")
    print()

    # 2. ON vs OFF ablation table
    print("[2] ON vs OFF Ablation")
    print("-" * 80)

    arch_on_off = {}
    for arch in ARCHITECTURES:
        on_values = [r.cooperation_ratio for r in results if r.architecture == arch and r.threshold_learning]
        off_values = [r.cooperation_ratio for r in results if r.architecture == arch and not r.threshold_learning]
        mean_on = mean(on_values) if on_values else 0.0
        mean_off = mean(off_values) if off_values else 0.0
        spread = mean_on - mean_off
        arch_on_off[arch] = {"mean_on": mean_on, "mean_off": mean_off, "spread": spread}

    print(f"{'Architecture':<15} | {'Mean ON':<10} | {'Mean OFF':<10} | {'Spread':<10}")
    print("-" * 80)
    for arch in ARCHITECTURES:
        stats = arch_on_off[arch]
        print(f"{arch:<15} | {stats['mean_on']:<10.4f} | {stats['mean_off']:<10.4f} | {stats['spread']:>+10.4f}")
    print()

    # 3. One-way ANOVA F-statistic
    print("[3] One-way ANOVA (between-architecture variance)")
    print("-" * 80)
    groups = [arch_coop_values[arch] for arch in ARCHITECTURES]
    f_stat = compute_one_way_anova(groups)
    print(f"F-statistic: {f_stat:.4f}")
    print()

    # 4. Planned contrasts with Cohen's d
    print("[4] Planned Contrasts (Cohen's d)")
    print("-" * 80)

    contrasts = [
        ("reactive", "dual_process"),
        ("dual_process", "metacognitive"),
        ("dual_process", "planning"),
    ]

    contrasts_results = {}
    for arch1, arch2 in contrasts:
        d = compute_cohens_d(arch_coop_values[arch1], arch_coop_values[arch2])
        contrasts_results[f"{arch1}_vs_{arch2}"] = {"cohens_d": d}
        print(f"  {arch1} vs {arch2}: d = {d:.4f}")
    print()

    # 5. Power analysis (recommended sample size for d=0.5 at 80% power)
    print("[5] Power Analysis (80% power, alpha=0.05, target d=0.5)")
    print("-" * 80)
    target_d = 0.5
    recommended_n = int(16 / (target_d ** 2)) + 1
    print(f"Recommended N >= {recommended_n} per cell for detecting d={target_d}")
    print()

    # Save results
    summary = {
        "architectures": ARCHITECTURES,
        "scenarios": [s.name for s in SCENARIOS],
        "total_runs": len(results),
        "f_statistic": f_stat,
        "contrasts": contrasts_results,
        "architecture_stats": arch_on_off,
        "ranked_architectures": [
            {"rank": i, "architecture": arch, "mean_coop": m, "std_dev": s, "n_obs": n}
            for i, (arch, m, s, n) in enumerate(arch_stats, 1)
        ],
        "power_analysis": {
            "target_effect_size": target_d,
            "recommended_n": recommended_n,
        },
    }

    return summary


# ======== SUMMARY GENERATION ========

def generate_summary_markdown(
    start_time: datetime,
    end_time: datetime,
    summary: dict,
    replicates: int,
    output_dir: Path,
) -> None:
    """Generate overnight tournament summary markdown.

    Args:
        start_time: Run start time
        end_time: Run end time
        summary: Analysis summary dict
        replicates: Replicates used
        output_dir: Output directory
    """
    lines = []
    lines.append("# Full Tournament - Overnight Summary")
    lines.append("")

    duration_hours = (end_time - start_time).total_seconds() / 3600
    total_runs = summary["total_runs"]

    lines.append(f"**Started:** {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Finished:** {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Duration:** {duration_hours:.1f} hours")
    lines.append(f"**Architectures:** {len(ARCHITECTURES)}")
    lines.append(f"**Scenarios:** {len(SCENARIOS)}")
    lines.append(f"**Replicates per cell:** {replicates}")
    lines.append(f"**Total runs:** {total_runs:,}")
    lines.append("")

    # Leaderboard
    lines.append("## Architecture Rankings (Threshold Learning ON)")
    lines.append("")
    lines.append("| Rank | Architecture | Mean Cooperation | Std Dev | N Obs |")
    lines.append("|------|-------------|------------------|---------|-------|")

    for entry in summary["ranked_architectures"]:
        lines.append(
            f"| {entry['rank']} | {entry['architecture']} | "
            f"{entry['mean_coop']:.4f} | {entry['std_dev']:.4f} | {entry['n_obs']} |"
        )
    lines.append("")

    # ON vs OFF
    lines.append("## ON vs OFF Ablation")
    lines.append("")
    lines.append("| Architecture | Mean ON | Mean OFF | Spread |")
    lines.append("|-------------|---------|----------|--------|")

    for arch in ARCHITECTURES:
        stats = summary["architecture_stats"][arch]
        lines.append(
            f"| {arch} | {stats['mean_on']:.4f} | {stats['mean_off']:.4f} | {stats['spread']:+.4f} |"
        )
    lines.append("")

    # ANOVA
    lines.append("## Statistical Analysis")
    lines.append("")
    lines.append(f"**One-way ANOVA F-statistic:** {summary['f_statistic']:.4f}")
    lines.append("")
    lines.append("**Planned Contrasts (Cohen's d):**")
    for contrast_name, contrast_data in summary["contrasts"].items():
        lines.append(f"- {contrast_name}: d = {contrast_data['cohens_d']:.4f}")
    lines.append("")

    # Power analysis
    lines.append("## Power Analysis")
    lines.append("")
    lines.append(
        f"Recommended N >= {summary['power_analysis']['recommended_n']} per cell "
        f"(80% power, alpha=0.05, target d={summary['power_analysis']['target_effect_size']})"
    )
    lines.append("")

    # Write
    summary_path = output_dir / "overnight_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Summary written to: {summary_path}")


# ======== MAIN ========

def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Overnight runner for the full tournament with threshold learning"
    )
    parser.add_argument(
        "--time-budget-hours", type=float, default=9.0,
        help="Total time budget in hours (default: 9.0)",
    )
    parser.add_argument(
        "--replicates", type=int, default=0,
        help="Replicates per cell (0 = auto-compute from pilot or time budget, default: 0)",
    )
    parser.add_argument(
        "--skip-pilot-load", action="store_true",
        help="Skip loading pilot results",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-retries", type=int, default=10,
        help="Max crash-recovery retries before giving up (default: 10)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # System guards
    _check_disk_space()
    _prevent_sleep()

    try:
        _run_tournament_overnight(args, output_dir)
    finally:
        _allow_sleep()


def _run_tournament_overnight(args: argparse.Namespace, output_dir: Path) -> None:
    """Execute the overnight tournament run."""
    overall_start = datetime.now()
    time_budget_seconds = args.time_budget_hours * 3600

    print()
    print("=" * 80)
    print("FULL TOURNAMENT - OVERNIGHT RUNNER")
    print("=" * 80)
    print()
    print(f"Architectures: {len(ARCHITECTURES)} ({', '.join(ARCHITECTURES)})")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Time budget: {args.time_budget_hours:.1f} hours")
    print(f"Output directory: {output_dir}")
    print(f"Started: {overall_start.strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Phase 1: Load pilot results (if available)
    pilot_results = None
    if not args.skip_pilot_load:
        pilot_path = Path("data/experiments/pilot_tournament/summary.json")
        pilot_results = load_pilot_results(pilot_path)

    # Compute replicates
    if args.replicates > 0:
        replicates = args.replicates
        print(f"Using user-specified replicates: {replicates}")
    elif pilot_results and "num_replicates" in pilot_results:
        # Use pilot's recommended N (if available)
        replicates = pilot_results.get("num_replicates", 100)
        print(f"Using pilot-recommended replicates: {replicates}")
    else:
        # Auto-compute from time budget
        replicates = compute_replicates_from_time_budget(
            args.time_budget_hours,
            len(ARCHITECTURES),
            len(SCENARIOS),
        )
        print(f"Auto-computed replicates from time budget: {replicates}")

    estimated_runs = len(ARCHITECTURES) * len(SCENARIOS) * replicates * 2
    estimated_hours = estimated_runs * SECONDS_PER_RUN / 3600
    print(f"Estimated: {estimated_runs:,} total runs (~{estimated_hours:.1f} hours)")
    print()

    # Phase 2: Tournament
    results = run_tournament_with_checkpointing(
        output_dir,
        replicates,
        max_retries=args.max_retries,
        time_budget_seconds=time_budget_seconds,
    )

    # Save raw results
    results_path = output_dir / "results.json"
    print(f"Saving raw results to {results_path}...")
    with open(results_path, "w") as f:
        json.dump(
            [
                {
                    "architecture": r.architecture,
                    "scenario": r.scenario,
                    "replicate": r.replicate,
                    "seed": r.seed,
                    "threshold_learning": r.threshold_learning,
                    "cooperation_ratio": r.cooperation_ratio,
                    "agents_alive": r.agents_alive,
                    "total_cooperation": r.total_cooperation,
                    "total_aggression": r.total_aggression,
                    "avg_trust_density": r.avg_trust_density,
                    "thresholds": r.thresholds,
                }
                for r in results
            ],
            f,
            indent=2,
        )

    # Phase 3: Analysis
    summary = analyze_results(results, output_dir)

    # Save summary JSON
    summary_path = output_dir / "summary.json"
    print(f"Saving summary to {summary_path}...")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Summary
    overall_end = datetime.now()
    generate_summary_markdown(
        overall_start, overall_end, summary, replicates, output_dir
    )

    # Final report
    total_duration = (overall_end - overall_start).total_seconds()

    print()
    print("=" * 80)
    print("OVERNIGHT TOURNAMENT COMPLETE")
    print("=" * 80)
    print(f"Total duration: {total_duration / 3600:.1f} hours")
    print(f"Total runs: {len(results):,}")
    print(f"Output: {output_dir}")
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")
    print(f"Report: {output_dir / 'overnight_summary.md'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
