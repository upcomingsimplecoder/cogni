"""Integration tests for normative architecture — full tick loop."""

import pytest
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture
def normative_engine():
    config = SimulationConfig(
        num_agents=4, max_ticks=100, world_width=16, world_height=16,
        default_architecture="normative", seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine


def test_normative_agents_run_without_error(normative_engine):
    for _ in range(100):
        if normative_engine.is_over():
            break
        normative_engine.step_all()
    assert normative_engine.state.tick > 0


def test_normative_agents_have_norm_state(normative_engine):
    for _ in range(10):
        if normative_engine.is_over():
            break
        normative_engine.step_all()

    for agent in normative_engine.registry.living_agents():
        state = normative_engine.registry.get_cognitive_state(agent.agent_id, "normative")
        assert state is not None
        assert state.state_type() == "normative"


def test_norms_develop_over_time(normative_engine):
    for _ in range(50):
        if normative_engine.is_over():
            break
        normative_engine.step_all()

    agents = normative_engine.registry.living_agents()
    if not agents:
        pytest.skip("All agents died")

    any_norms = False
    for agent in agents:
        state = normative_engine.registry.get_cognitive_state(agent.agent_id, "normative")
        if state and state.norms:
            any_norms = True
            break

    assert any_norms, "Expected some norms to develop after 50 ticks"


def test_reputation_tracked(normative_engine):
    for _ in range(50):
        if normative_engine.is_over():
            break
        normative_engine.step_all()

    agents = normative_engine.registry.living_agents()
    if not agents:
        pytest.skip("All agents died")

    any_reputation = any(
        normative_engine.registry.get_cognitive_state(agent.agent_id, "normative").reputation
        for agent in agents
        if normative_engine.registry.get_cognitive_state(agent.agent_id, "normative") is not None
    )
    assert any_reputation, "Expected some reputation entries after 50 ticks"
