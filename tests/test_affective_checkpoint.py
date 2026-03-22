"""Tests for affective architecture checkpoint save/load."""

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.persistence.serializer import StateSerializer
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture
def affective_engine():
    config = SimulationConfig(
        num_agents=3,
        max_ticks=50,
        world_width=16,
        world_height=16,
        default_architecture="affective",
        seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    for _ in range(10):
        if engine.is_over():
            break
        engine.step_all()
    return engine


def test_serialize_includes_affective_states(affective_engine):
    serializer = StateSerializer()
    data = serializer.serialize(affective_engine)
    assert "cognitive_states" in data
    cog_states = data["cognitive_states"]
    has_affective = any(
        "affective" in agent_states
        for agent_states in cog_states.values()
    )
    assert has_affective


def test_roundtrip_preserves_affective_state(affective_engine):
    serializer = StateSerializer()
    data = serializer.serialize(affective_engine)

    agent = affective_engine.registry.living_agents()[0]
    state_before = affective_engine.registry.get_cognitive_state(
        agent.agent_id, "affective"
    )
    if state_before is None:
        pytest.skip("No affective state built up in 10 ticks")

    engine2 = serializer.deserialize(data)
    agent2 = engine2.registry.living_agents()[0]
    state_after = engine2.registry.get_cognitive_state(
        agent2.agent_id, "affective"
    )
    assert state_after is not None
    assert state_after.state_type() == "affective"
    assert state_after.threat_sensitivity == pytest.approx(state_before.threat_sensitivity, abs=0.01)
    assert state_after.regulation_capacity == pytest.approx(state_before.regulation_capacity, abs=0.01)


def test_roundtrip_preserves_baselines(affective_engine):
    serializer = StateSerializer()
    data = serializer.serialize(affective_engine)

    agent = affective_engine.registry.living_agents()[0]
    state_before = affective_engine.registry.get_cognitive_state(
        agent.agent_id, "affective"
    )
    if state_before is None:
        pytest.skip("No affective state built up in 10 ticks")

    engine2 = serializer.deserialize(data)
    agent2 = engine2.registry.living_agents()[0]
    state_after = engine2.registry.get_cognitive_state(
        agent2.agent_id, "affective"
    )
    assert state_after.threat_baseline == pytest.approx(state_before.threat_baseline, abs=0.01)
    assert state_after.reward_baseline == pytest.approx(state_before.reward_baseline, abs=0.01)
    assert state_after.social_baseline == pytest.approx(state_before.social_baseline, abs=0.01)
