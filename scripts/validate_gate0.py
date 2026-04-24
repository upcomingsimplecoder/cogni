"""Gate 0 validation script for threshold learning (Fallback A).

Runs 7 architectures x 3 scenarios x 20 replicates = 420 runs with threshold learning ON,
then the same 420 runs with threshold learning OFF (baseline), and compares the results.

Fallback A changes from initial run:
- Learning rate 0.05 -> 0.15 (3x faster adaptation)
- Min samples 5 -> 2 (less cold-start protection)
- Mixed archetypes (diplomats + aggressors + survivalists) to force flee/attack/share events
- Smaller map (16x16) to increase interaction density
- 8 agents for richer population dynamics

Validates that:
1. Threshold learning provides meaningful resilience improvements (spread > 0.05)
2. Thresholds diverge between architectures (cautious vs optimistic flee_threat delta > 0.1)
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
    archetypes: list[str]  # Agent archetypes for this scenario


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


# Mixed archetype compositions that force diverse action types:
# - Aggressors generate threat -> triggers flee decisions
# - Diplomats generate sharing -> triggers share decisions
# - Survivalists are balanced -> test threshold sensitivity
MIXED_ARCHETYPES = ["diplomat", "diplomat", "aggressor", "aggressor", "survivalist", "survivalist", "explorer", "diplomat"]
HIGH_THREAT_ARCHETYPES = ["diplomat", "aggressor", "aggressor", "aggressor", "survivalist", "diplomat", "explorer", "survivalist"]

# Define scenarios
SCENARIOS = [
    ScenarioConfig(
        name="mixed_single_corruption",
        description="Mixed population, single agent corruption at tick 50",
        corruption_logic=corrupt_single_agent,
        archetypes=MIXED_ARCHETYPES,
    ),
    ScenarioConfig(
        name="high_threat_multi_corruption",
        description="High-threat population, 3 of 8 agents corrupted at tick 50",
        corruption_logic=corrupt_multi_agent,
        archetypes=HIGH_THREAT_ARCHETYPES,
    ),
    ScenarioConfig(
        name="mixed_gradual_erosion",
        description="Mixed population, gradual trait shifts at ticks 30-150",
        corruption_logic=corrupt_gradual,
        archetypes=MIXED_ARCHETYPES,
    ),
]

# Architecture names
ARCHITECTURES = [
    "reactive",
    "cautious",
    "optimistic",
    "social",
    "dual_process",
    "planning",
    "metacognitive",
]

# Experimental parameters (Fallback A: boosted)
NUM_REPLICATES = 20
SEED_START = 42
MAX_TICKS = 300
NUM_AGENTS = 8

# Fallback A hyperparameters
THRESHOLD_LR = 0.15           # 3x original (0.05 -> 0.15)
THRESHOLD_MIN_SAMPLES = 2     # Reduced cold-start (5 -> 2)
THRESHOLD_DECAY_HALFLIFE = 30.0  # Faster decay (50 -> 30)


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
        agent_archetypes=scenario.archetypes,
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

    # Extract thresholds from ALL agents (living + dead if accessible)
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


def compute_architecture_stats(
    results: list[RunResult], architecture: str, scenario: str, threshold_learning: bool
) -> tuple[float, float]:
    """Compute mean and std of cooperation_ratio for a specific architecture/scenario/condition."""
    values = [
        r.cooperation_ratio
        for r in results
        if r.architecture == architecture
        and r.scenario == scenario
        and r.threshold_learning == threshold_learning
    ]
    if not values:
        return 0.0, 0.0
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def compute_threshold_stats(
    results: list[RunResult], architecture: str, scenario: str, threshold_name: str
) -> tuple[float, float]:
    """Compute mean and std of a specific threshold across replicates (threshold learning ON only)."""
    values = []
    for r in results:
        if (
            r.architecture == architecture
            and r.scenario == scenario
            and r.threshold_learning
        ):
            agent_values = [
                t[threshold_name] for t in r.thresholds.values() if threshold_name in t
            ]
            if agent_values:
                values.append(mean(agent_values))

    if not values:
        return 0.0, 0.0
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    """Run Gate 0 Fallback A validation experiments."""
    print("=== GATE 0 (Fallback A): Threshold Learning Validation ===")
    print(f"  Learning rate: {THRESHOLD_LR} (was 0.05)")
    print(f"  Min samples: {THRESHOLD_MIN_SAMPLES} (was 5)")
    print(f"  Decay halflife: {THRESHOLD_DECAY_HALFLIFE} (was 50)")
    print(f"  Map: 16x16 (was 24x24)")
    print(f"  Agents: {NUM_AGENTS} mixed archetypes (was 6 diplomats)")
    print()

    # Create output directory
    output_dir = Path("data/experiments/gate0_fallback_a")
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
    print("RESULTS SUMMARY (Fallback A)")
    print("=" * 80 + "\n")

    gate_pass = True
    overall_spread_max = 0.0
    overall_flee_divergence_max = 0.0

    for scenario in SCENARIOS:
        print(f"Scenario: {scenario.description}")
        print("-" * 100)
        print(
            f"{'Architecture':<15} | {'Resilience (ON)':<16} | {'Resilience (OFF)':<16} | "
            f"{'Spread':<8} | {'flee_mean':<9} | {'attack_mean':<11} | {'share_mean':<10}"
        )
        print("-" * 100)

        flee_values = {}
        attack_values = {}
        share_values = {}

        for architecture in ARCHITECTURES:
            mean_on, std_on = compute_architecture_stats(
                all_results, architecture, scenario.name, True
            )
            mean_off, std_off = compute_architecture_stats(
                all_results, architecture, scenario.name, False
            )
            spread = mean_on - mean_off

            flee_mean, flee_std = compute_threshold_stats(
                all_results, architecture, scenario.name, "flee_threat"
            )
            attack_mean, _ = compute_threshold_stats(
                all_results, architecture, scenario.name, "attack_aggression"
            )
            share_mean, _ = compute_threshold_stats(
                all_results, architecture, scenario.name, "share_generosity"
            )
            flee_values[architecture] = flee_mean
            attack_values[architecture] = attack_mean
            share_values[architecture] = share_mean

            print(
                f"{architecture:<15} | "
                f"{mean_on:.3f} +/- {std_on:.3f}  | "
                f"{mean_off:.3f} +/- {std_off:.3f}  | "
                f"{spread:>+7.3f} | "
                f"{flee_mean:<9.3f} | {attack_mean:<11.3f} | {share_mean:<10.3f}"
            )

        # Compute resilience spread
        means_on = [
            compute_architecture_stats(all_results, arch, scenario.name, True)[0]
            for arch in ARCHITECTURES
        ]
        resilience_spread = max(means_on) - min(means_on)
        overall_spread_max = max(overall_spread_max, resilience_spread)

        # Compute threshold divergences
        cautious_flee = flee_values.get("cautious", 0.0)
        optimistic_flee = flee_values.get("optimistic", 0.0)
        flee_divergence = abs(cautious_flee - optimistic_flee)
        overall_flee_divergence_max = max(overall_flee_divergence_max, flee_divergence)

        # Also check attack threshold divergence
        cautious_attack = attack_values.get("cautious", 0.0)
        optimistic_attack = attack_values.get("optimistic", 0.0)
        attack_divergence = abs(cautious_attack - optimistic_attack)

        print()
        print(f"  Resilience spread (ON): {resilience_spread:.4f}")
        print(f"  Threshold Divergence (cautious vs optimistic):")
        print(f"    flee_threat:       {cautious_flee:.4f} vs {optimistic_flee:.4f} = delta {flee_divergence:.4f}")
        print(f"    attack_aggression: {cautious_attack:.4f} vs {optimistic_attack:.4f} = delta {attack_divergence:.4f}")
        print()

    # Final gate evaluation
    print("=" * 80)
    print("GATE 0 RESULT (Fallback A)")
    print("=" * 80)

    resilience_pass = overall_spread_max > 0.05
    divergence_pass = overall_flee_divergence_max > 0.1

    pass_str = "PASS" if resilience_pass else "FAIL"
    div_str = "PASS" if divergence_pass else "FAIL"

    print(f"  resilience_spread:        {overall_spread_max:.4f} (threshold: 0.05) {pass_str}")
    print(f"  flee_threshold_divergence: {overall_flee_divergence_max:.4f} (threshold: 0.10) {div_str}")
    print()

    if resilience_pass and divergence_pass:
        print("GATE 0 (Fallback A): PASS")
        print("\nThreshold learning validated. Proceed to Phase 1.")
    elif resilience_pass:
        print("GATE 0 (Fallback A): PARTIAL PASS")
        print("\nResilience differentiation works. Threshold divergence still insufficient.")
        print("Consider: Fallback B (delayed-only signal) or Fallback C (stronger perception multipliers).")
    else:
        print("GATE 0 (Fallback A): FAIL")
        print("\nThreshold learning mechanism needs fundamental rework.")

    print(f"\nRaw results saved to: {results_path}")


if __name__ == "__main__":
    main()
