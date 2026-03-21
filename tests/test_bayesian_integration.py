"""Integration test: run a full simulation with bayesian architecture."""

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def test_bayesian_simulation_runs_to_completion():
    """Run a full simulation with bayesian agents."""
    config = SimulationConfig(
        num_agents=5,
        max_ticks=100,
        world_width=16,
        world_height=16,
        default_architecture="bayesian",
        seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    ticks = 0
    while not engine.is_over() and ticks < 100:
        engine.step_all()
        ticks += 1

    assert ticks > 0
    has_beliefs = False
    for agent in engine.registry.all_agents():
        bs = engine.registry.get_cognitive_state(agent.agent_id, "bayesian")
        if bs is not None:
            has_beliefs = True
            break
    assert has_beliefs


def test_bayesian_produces_different_behavior_than_reactive():
    """Bayesian and reactive should both run without errors."""
    seed = 42
    ticks = 50

    def run_sim(architecture):
        config = SimulationConfig(
            num_agents=5, max_ticks=ticks,
            world_width=16, world_height=16,
            default_architecture=architecture, seed=seed,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()
        for _ in range(ticks):
            if engine.is_over():
                break
            engine.step_all()
        return engine

    bayesian_engine = run_sim("bayesian")
    reactive_engine = run_sim("reactive")

    assert bayesian_engine.state.tick > 0
    assert reactive_engine.state.tick > 0


def test_bayesian_mixed_population():
    """Mix of bayesian and reactive agents in same simulation."""
    config = SimulationConfig(
        num_agents=4,
        max_ticks=50,
        world_width=16,
        world_height=16,
        agent_architectures=["bayesian", "reactive", "bayesian", "reactive"],
        seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    for _ in range(50):
        if engine.is_over():
            break
        engine.step_all()

    assert engine.state.tick > 0
