"""Tests for normative architecture checkpoint save/load."""

import pytest
from cogniarch.config import SimulationConfig
from cogniarch.persistence.serializer import StateSerializer
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture
def normative_engine():
    config = SimulationConfig(
        num_agents=3, max_ticks=50, world_width=16, world_height=16,
        default_architecture="normative", seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    for _ in range(10):
        if engine.is_over():
            break
        engine.step_all()
    return engine


def test_serialize_includes_normative_states(normative_engine):
    serializer = StateSerializer()
    data = serializer.serialize(normative_engine)
    assert "cognitive_states" in data
    cog_states = data["cognitive_states"]
    has_normative = any(
        "normative" in agent_states
        for agent_states in cog_states.values()
    )
    assert has_normative


def test_roundtrip_preserves_normative_state(normative_engine):
    serializer = StateSerializer()
    data = serializer.serialize(normative_engine)

    agent = normative_engine.registry.living_agents()[0]
    state_before = normative_engine.registry.get_cognitive_state(agent.agent_id, "normative")
    if state_before is None:
        pytest.skip("No normative state built up in 10 ticks")

    engine2 = serializer.deserialize(data)
    agent2 = engine2.registry.living_agents()[0]
    state_after = engine2.registry.get_cognitive_state(agent2.agent_id, "normative")
    assert state_after is not None
    assert state_after.state_type() == "normative"
    assert state_after.conformity_pressure == pytest.approx(state_before.conformity_pressure, abs=0.01)
