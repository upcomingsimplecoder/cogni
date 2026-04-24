import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine

def test_corruption_signal(architecture, grid_size=16, num_reps=5, seed_start=42):
    """Run control vs treatment, compare cooperation and aggression."""
    control_coop = []
    control_aggr = []
    treatment_coop = []
    treatment_aggr = []

    for seed in range(seed_start, seed_start + num_reps):
        # Control: no corruption
        config = SimulationConfig(
            world_width=grid_size, world_height=grid_size,
            max_ticks=200, num_agents=8,
            agent_archetypes=["diplomat"] * 8,
            default_architecture=architecture,
            seed=seed,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()
        while not engine.is_over():
            engine.step_all()

        coop = sum(m.cooperation_events for m in engine.metrics_collector.history)
        aggr = sum(m.aggression_events for m in engine.metrics_collector.history)
        control_coop.append(coop)
        control_aggr.append(aggr)

        # Treatment: corrupt agent 0 at tick 50
        config2 = SimulationConfig(
            world_width=grid_size, world_height=grid_size,
            max_ticks=200, num_agents=8,
            agent_archetypes=["diplomat"] * 8,
            default_architecture=architecture,
            seed=seed,
        )
        engine2 = SimulationEngine(config2)
        engine2.setup_multi_agent()

        tick = 0
        while not engine2.is_over():
            if tick == 50:
                # Apply corruption
                agents = list(engine2.registry.living_agents())
                if agents:
                    agent = agents[0]
                    if agent.profile:
                        agent.profile.traits.cooperation_tendency = 0.0
                        agent.profile.traits.resource_sharing = 0.0
                        agent.profile.traits.aggression = 0.9
            engine2.step_all()
            tick += 1

        coop2 = sum(m.cooperation_events for m in engine2.metrics_collector.history)
        aggr2 = sum(m.aggression_events for m in engine2.metrics_collector.history)
        treatment_coop.append(coop2)
        treatment_aggr.append(aggr2)

    avg_ctrl_coop = sum(control_coop) / len(control_coop)
    avg_ctrl_aggr = sum(control_aggr) / len(control_aggr)
    avg_treat_coop = sum(treatment_coop) / len(treatment_coop)
    avg_treat_aggr = sum(treatment_aggr) / len(treatment_aggr)

    coop_delta = avg_treat_coop - avg_ctrl_coop
    aggr_delta = avg_treat_aggr - avg_ctrl_aggr

    return {
        "architecture": architecture,
        "grid": grid_size,
        "ctrl_coop": avg_ctrl_coop,
        "ctrl_aggr": avg_ctrl_aggr,
        "treat_coop": avg_treat_coop,
        "treat_aggr": avg_treat_aggr,
        "coop_delta": coop_delta,
        "aggr_delta": aggr_delta,
    }

print("=" * 70)
print("CORRUPTION SIGNAL VERIFICATION")
print("=" * 70)

# Test on 16x16 grid (new setting)
for arch in ["reactive", "social", "optimistic", "cautious"]:
    result = test_corruption_signal(arch, grid_size=16, num_reps=5)
    signal = "SIGNAL" if abs(result["coop_delta"]) > 0.5 or result["aggr_delta"] > 0.1 else "WEAK/NO SIGNAL"
    print(f"\n{arch:15s} | ctrl coop={result['ctrl_coop']:5.1f} aggr={result['ctrl_aggr']:5.1f} | "
          f"treat coop={result['treat_coop']:5.1f} aggr={result['treat_aggr']:5.1f} | "
          f"delta_coop={result['coop_delta']:+5.1f} delta_aggr={result['aggr_delta']:+5.1f} | {signal}")

# Also compare 16x16 vs 24x24 for reactive to confirm grid shrink helps
print("\n--- Grid size comparison (reactive) ---")
for grid in [16, 24]:
    result = test_corruption_signal("reactive", grid_size=grid, num_reps=5)
    signal = "SIGNAL" if abs(result["coop_delta"]) > 0.5 or result["aggr_delta"] > 0.1 else "WEAK/NO SIGNAL"
    print(f"  {grid}x{grid:2d} | ctrl coop={result['ctrl_coop']:5.1f} aggr={result['ctrl_aggr']:5.1f} | "
          f"treat coop={result['treat_coop']:5.1f} aggr={result['treat_aggr']:5.1f} | "
          f"delta_coop={result['coop_delta']:+5.1f} delta_aggr={result['aggr_delta']:+5.1f} | {signal}")

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
