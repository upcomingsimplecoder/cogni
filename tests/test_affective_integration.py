"""Integration tests for affective architecture — full tick loop."""

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture
def affective_engine():
    config = SimulationConfig(
        num_agents=4,
        max_ticks=100,
        world_width=16,
        world_height=16,
        default_architecture="affective",
        seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine


def test_affective_agents_run_without_error(affective_engine):
    """Full 100-tick simulation completes without crash."""
    for _ in range(100):
        if affective_engine.is_over():
            break
        affective_engine.step_all()
    assert affective_engine.current_tick > 0


def test_affective_agents_have_emotional_state(affective_engine):
    """After running, all agents should have AffectiveState in registry."""
    for _ in range(10):
        if affective_engine.is_over():
            break
        affective_engine.step_all()

    for agent in affective_engine.registry.living_agents():
        state = affective_engine.registry.get_cognitive_state(agent.agent_id, "affective")
        assert state is not None
        assert state.state_type() == "affective"


def test_emotions_change_over_time(affective_engine):
    """Emotions should not stay at initial values after 50 ticks."""
    for _ in range(50):
        if affective_engine.is_over():
            break
        affective_engine.step_all()

    agents = affective_engine.registry.living_agents()
    if not agents:
        pytest.skip("All agents died")

    any_changed = False
    for agent in agents:
        state = affective_engine.registry.get_cognitive_state(agent.agent_id, "affective")
        if state is None:
            continue
        if (
            abs(state.threat_sensitivity - state.threat_baseline) > 0.01
            or abs(state.reward_sensitivity - state.reward_baseline) > 0.01
            or abs(state.social_bonding - state.social_baseline) > 0.01
        ):
            any_changed = True
            break

    assert any_changed, "Expected some emotion change after 50 ticks"


def test_regulation_depletes_under_stress(affective_engine):
    """At least one agent should have regulation below 1.0 after simulation."""
    for _ in range(50):
        if affective_engine.is_over():
            break
        affective_engine.step_all()

    agents = affective_engine.registry.living_agents()
    if not agents:
        pytest.skip("All agents died")

    any_depleted = any(
        affective_engine.registry.get_cognitive_state(agent.agent_id, "affective").regulation_capacity < 0.99
        for agent in agents
        if affective_engine.registry.get_cognitive_state(agent.agent_id, "affective") is not None
    )
    assert any_depleted, "Expected some regulation depletion after 50 ticks"
