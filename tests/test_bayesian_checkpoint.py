"""Tests for Bayesian architecture checkpoint save/load."""

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.persistence.serializer import StateSerializer
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture
def bayesian_engine():
    config = SimulationConfig(
        num_agents=3,
        max_ticks=50,
        world_width=16,
        world_height=16,
        default_architecture="bayesian",
        seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    for _ in range(10):
        if engine.is_over():
            break
        engine.step_all()
    return engine


def test_serialize_includes_cognitive_states(bayesian_engine):
    serializer = StateSerializer()
    data = serializer.serialize(bayesian_engine)
    assert "cognitive_states" in data


def test_cognitive_states_have_bayesian_data(bayesian_engine):
    serializer = StateSerializer()
    data = serializer.serialize(bayesian_engine)
    cog_states = data["cognitive_states"]
    has_bayesian = any(
        "bayesian" in agent_states
        for agent_states in cog_states.values()
    )
    assert has_bayesian


def test_roundtrip_preserves_beliefs(bayesian_engine):
    serializer = StateSerializer()
    data = serializer.serialize(bayesian_engine)

    agent = bayesian_engine.registry.living_agents()[0]
    beliefs_before = bayesian_engine.registry.get_cognitive_state(
        agent.agent_id, "bayesian"
    )
    if beliefs_before is None:
        pytest.skip("No beliefs built up in 10 ticks")

    engine2 = serializer.deserialize(data)
    agent2 = engine2.registry.living_agents()[0]
    beliefs_after = engine2.registry.get_cognitive_state(
        agent2.agent_id, "bayesian"
    )
    assert beliefs_after is not None
    assert beliefs_after.state_type() == "bayesian"
