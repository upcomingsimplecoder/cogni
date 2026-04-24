"""Validate architecture fixes: optimistic no longer degenerate, cautious shows variance, mixed works."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def run_architecture_validation(architecture: str, num_reps: int = 20, agent_architectures: list[str] | None = None) -> list[float]:
    """Run quick validation: return cooperation_ratio for each replicate."""
    results = []
    for seed in range(42, 42 + num_reps):
        config_kwargs = {
            "world_width": 20,
            "world_height": 20,
            "max_ticks": 200,
            "num_agents": 8,
            "agent_archetypes": ["diplomat"] * 8,
            "seed": seed,
            "default_architecture": architecture,
        }
        if agent_architectures:
            config_kwargs["agent_architectures"] = agent_architectures

        config = SimulationConfig(**config_kwargs)
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        while not engine.is_over():
            engine.step_all()

        coop = sum(m.cooperation_events for m in engine.metrics_collector.history)
        aggr = sum(m.aggression_events for m in engine.metrics_collector.history)
        ratio = coop / (coop + aggr) if (coop + aggr) > 0 else 0.5
        results.append(ratio)

    return results


def main():
    print("=" * 60)
    print("Architecture Fix Validation")
    print("=" * 60)

    print("\n[1/3] Optimistic architecture (20 reps)...")
    t0 = time.time()
    opt_results = run_architecture_validation("optimistic")
    opt_mean = sum(opt_results) / len(opt_results)
    opt_std = (sum((x - opt_mean) ** 2 for x in opt_results) / len(opt_results)) ** 0.5
    dt = time.time() - t0
    print(f"  Mean: {opt_mean:.4f}  Std: {opt_std:.4f}  ({dt:.1f}s)")
    opt_pass = opt_std > 0.01
    print(f"  {'PASS' if opt_pass else 'FAIL'}: std > 0.01 (not degenerate)")

    print("\n[2/3] Cautious architecture (20 reps)...")
    t0 = time.time()
    caut_results = run_architecture_validation("cautious")
    caut_mean = sum(caut_results) / len(caut_results)
    caut_std = (sum((x - caut_mean) ** 2 for x in caut_results) / len(caut_results)) ** 0.5
    dt = time.time() - t0
    print(f"  Mean: {caut_mean:.4f}  Std: {caut_std:.4f}  ({dt:.1f}s)")
    caut_pass = caut_std > 0.02
    print(f"  {'PASS' if caut_pass else 'FAIL'}: std > 0.02 (not flat)")

    print("\n[3/3] Mixed architecture (5 reps)...")
    t0 = time.time()
    try:
        mixed_results = run_architecture_validation(
            "reactive",
            num_reps=5,
            agent_architectures=["social", "social", "social", "social", "reactive", "reactive", "reactive", "reactive"],
        )
        mixed_mean = sum(mixed_results) / len(mixed_results)
        mixed_std = (sum((x - mixed_mean) ** 2 for x in mixed_results) / len(mixed_results)) ** 0.5
        dt = time.time() - t0
        print(f"  Mean: {mixed_mean:.4f}  Std: {mixed_std:.4f}  ({dt:.1f}s)")
        mixed_pass = True
        print(f"  PASS: Mixed architecture completes without error")
    except Exception as e:
        dt = time.time() - t0
        print(f"  FAIL: {e}  ({dt:.1f}s)")
        mixed_pass = False

    print("\n" + "=" * 60)
    all_pass = opt_pass and caut_pass and mixed_pass
    print(f"Result: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 60)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
