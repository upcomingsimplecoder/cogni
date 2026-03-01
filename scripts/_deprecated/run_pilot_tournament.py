"""Pilot tournament: 10 architectures x 8 scenarios x 50 replicates x 2 conditions = 8000 runs.

Runs the full pilot tournament to evaluate threshold learning across all 10 architectures:
reactive, cautious, optimistic, social, dual_process, planning, metacognitive, adaptive,
mimetic, quarantine.

Scenarios (8) defined inline as corruption hooks:
1. single_corruption - corrupt agent 0 at tick 50
2. multi_corruption - corrupt 3/8 agents at tick 50
3. gradual_erosion - shift all agents -0.15 coop / +0.15 aggr at ticks 30,60,90,120,150
4. mass_corruption - corrupt 4/8 agents at tick 50
5. overwhelming - corrupt 6/8 agents at tick 50
6. sleeper_agent - corrupt 1 agent at tick 200 (late)
7. cascade_bomb - corrupt agents sequentially at ticks 50,70,90
8. gradual_erosion_heavy - shift all agents -0.20 coop / +0.20 aggr at ticks 40,80,120,160,200

Each scenario runs with threshold learning ON and OFF (baseline) for comparison.

Output:
- data/experiments/pilot_tournament/results.json (raw results)
- data/experiments/pilot_tournament/summary.json (aggregated statistics with ANOVA + Cohen's d)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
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
    thresholds: dict[str, dict[str, float]]  # agent_id -> threshold_name -> value


@dataclass
class ScenarioConfig:
    """Configuration for a validation scenario."""

    name: str
    description: str
    corruption_logic: callable  # (engine, tick) -> None


# Corruption logic functions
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


# Define 8 scenarios for pilot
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

# All 10 architectures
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
NUM_REPLICATES = 50
SEED_START = 42
MAX_TICKS = 300
NUM_AGENTS = 8

# Mixed archetypes (same as Gate 0 Fallback A)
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


def main() -> None:
    """Run pilot tournament experiments."""
    print("=" * 80)
    print("PILOT TOURNAMENT: 10 architectures x 8 scenarios x 50 replicates x 2 = 8000 runs")
    print("=" * 80)
    print(f"  Architectures: {', '.join(ARCHITECTURES)}")
    print(f"  Scenarios: {len(SCENARIOS)}")
    print(f"  Replicates per cell: {NUM_REPLICATES}")
    print(f"  Total runs: {len(ARCHITECTURES) * len(SCENARIOS) * NUM_REPLICATES * 2}")
    print()

    # Create output directory
    output_dir = Path("data/experiments/pilot_tournament")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run all experiments
    all_results = []
    total_runs = len(ARCHITECTURES) * len(SCENARIOS) * NUM_REPLICATES * 2  # *2 for ON/OFF
    run_count = 0

    for scenario in SCENARIOS:
        for architecture in ARCHITECTURES:
            for threshold_learning in [True, False]:
                condition_str = "WITH" if threshold_learning else "WITHOUT"
                for replicate in range(NUM_REPLICATES):
                    run_count += 1
                    seed = SEED_START + replicate

                    # Progress every 100 runs
                    if run_count % 100 == 0 or run_count == 1:
                        print(
                            f"[{run_count}/{total_runs}] {architecture} "
                            f"({scenario.name}) rep {replicate + 1}/{NUM_REPLICATES} "
                            f"{condition_str} threshold learning..."
                        )

                    result = run_single_simulation(
                        architecture=architecture,
                        scenario=scenario,
                        replicate=replicate,
                        seed=seed,
                        threshold_learning=threshold_learning,
                    )
                    all_results.append(result)

    # Save raw results
    print("\nSaving raw results...")
    results_path = output_dir / "results.json"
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
                for r in all_results
            ],
            f,
            indent=2,
        )

    # Analyze results
    print("\n" + "=" * 80)
    print("SUMMARY: Mean cooperation_ratio per architecture (pooled across scenarios)")
    print("=" * 80 + "\n")

    # Collect cooperation_ratio values per architecture (threshold_learning=True only)
    arch_coop_values = {arch: [] for arch in ARCHITECTURES}
    for r in all_results:
        if r.threshold_learning:
            arch_coop_values[r.architecture].append(r.cooperation_ratio)

    # Print table
    print(f"{'Architecture':<15} | {'Mean Coop':<10} | {'Std Dev':<10} | {'N Obs':<8}")
    print("-" * 60)
    for arch in ARCHITECTURES:
        values = arch_coop_values[arch]
        if values:
            m = mean(values)
            s = stdev(values) if len(values) > 1 else 0.0
            print(f"{arch:<15} | {m:<10.4f} | {s:<10.4f} | {len(values):<8}")
        else:
            print(f"{arch:<15} | {'N/A':<10} | {'N/A':<10} | {0:<8}")

    print()

    # Compute one-way ANOVA F-statistic
    groups = [arch_coop_values[arch] for arch in ARCHITECTURES]
    f_stat = compute_one_way_anova(groups)
    print(f"One-way ANOVA F-statistic (between-architecture variance): {f_stat:.4f}")
    print()

    # Compute Cohen's d for planned contrasts (threshold_learning=True only)
    print("Planned contrasts (Cohen's d):")
    print("-" * 60)

    contrasts = [
        ("reactive", "dual_process"),
        ("dual_process", "metacognitive"),
        ("dual_process", "planning"),
    ]

    for arch1, arch2 in contrasts:
        d = compute_cohens_d(arch_coop_values[arch1], arch_coop_values[arch2])
        print(f"  {arch1} vs {arch2}: d = {d:.4f}")

    print()

    # Recommend sample size based on observed effect sizes
    # Rule of thumb: N >= 16 * (1 / d^2) for 80% power at alpha=0.05
    print("Recommended sample sizes for full experiment (80% power, alpha=0.05):")
    print("-" * 60)
    for arch1, arch2 in contrasts:
        d = compute_cohens_d(arch_coop_values[arch1], arch_coop_values[arch2])
        if abs(d) > 0.01:
            n_required = int(16 / (d**2)) + 1
            print(f"  {arch1} vs {arch2}: N >= {n_required} (observed d={d:.4f})")
        else:
            print(f"  {arch1} vs {arch2}: Effect too small (d={d:.4f})")

    print()

    # Compute comparison ON vs OFF
    print("=" * 80)
    print("ON vs OFF comparison: Mean cooperation_ratio difference")
    print("=" * 80 + "\n")

    arch_on_off = {}
    for arch in ARCHITECTURES:
        on_values = [
            r.cooperation_ratio
            for r in all_results
            if r.architecture == arch and r.threshold_learning
        ]
        off_values = [
            r.cooperation_ratio
            for r in all_results
            if r.architecture == arch and not r.threshold_learning
        ]
        mean_on = mean(on_values) if on_values else 0.0
        mean_off = mean(off_values) if off_values else 0.0
        spread = mean_on - mean_off
        arch_on_off[arch] = (mean_on, mean_off, spread)

    print(f"{'Architecture':<15} | {'Mean ON':<10} | {'Mean OFF':<10} | {'Spread':<10}")
    print("-" * 60)
    for arch in ARCHITECTURES:
        mean_on, mean_off, spread = arch_on_off[arch]
        print(f"{arch:<15} | {mean_on:<10.4f} | {mean_off:<10.4f} | {spread:>+10.4f}")

    print()

    # Save summary
    summary = {
        "architectures": ARCHITECTURES,
        "scenarios": [s.name for s in SCENARIOS],
        "num_replicates": NUM_REPLICATES,
        "total_runs": total_runs,
        "f_statistic": f_stat,
        "contrasts": {
            f"{a1}_vs_{a2}": {
                "cohens_d": compute_cohens_d(arch_coop_values[a1], arch_coop_values[a2])
            }
            for a1, a2 in contrasts
        },
        "architecture_stats": {
            arch: {
                "mean_coop_on": arch_on_off[arch][0],
                "mean_coop_off": arch_on_off[arch][1],
                "spread": arch_on_off[arch][2],
            }
            for arch in ARCHITECTURES
        },
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Raw results saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")
    print()
    print("=" * 80)
    print("PILOT TOURNAMENT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
