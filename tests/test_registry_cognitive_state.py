"""Tests for cognitive state storage in AgentRegistry."""

import pytest

from cogniarch.agents.identity import AgentID
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


class FakeCogState:
    def __init__(self, value=0):
        self.value = value

    def export_state(self) -> dict:
        return {"value": self.value}

    def import_state(self, data: dict) -> None:
        self.value = data["value"]

    def state_type(self) -> str:
        return "fake"


@pytest.fixture
def engine():
    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=8, world_height=8)
    return SimulationEngine(config)


def test_register_and_get_cognitive_state(engine):
    aid = AgentID()
    state = FakeCogState(42)
    engine.registry.register_cognitive_state(aid, "fake", state)
    retrieved = engine.registry.get_cognitive_state(aid, "fake")
    assert retrieved is state
    assert retrieved.value == 42


def test_get_cognitive_state_returns_none_for_missing(engine):
    aid = AgentID()
    assert engine.registry.get_cognitive_state(aid, "fake") is None


def test_get_cognitive_state_returns_none_for_wrong_type(engine):
    aid = AgentID()
    state = FakeCogState(42)
    engine.registry.register_cognitive_state(aid, "fake", state)
    assert engine.registry.get_cognitive_state(aid, "other") is None


def test_multiple_state_types_per_agent(engine):
    aid = AgentID()
    state1 = FakeCogState(1)
    state2 = FakeCogState(2)
    engine.registry.register_cognitive_state(aid, "type_a", state1)
    engine.registry.register_cognitive_state(aid, "type_b", state2)
    assert engine.registry.get_cognitive_state(aid, "type_a").value == 1
    assert engine.registry.get_cognitive_state(aid, "type_b").value == 2


def test_get_all_cognitive_states(engine):
    aid = AgentID()
    state1 = FakeCogState(1)
    state2 = FakeCogState(2)
    engine.registry.register_cognitive_state(aid, "type_a", state1)
    engine.registry.register_cognitive_state(aid, "type_b", state2)
    all_states = engine.registry.get_all_cognitive_states(aid)
    assert len(all_states) == 2
    assert "type_a" in all_states
    assert "type_b" in all_states


def test_get_all_cognitive_states_empty(engine):
    aid = AgentID()
    assert engine.registry.get_all_cognitive_states(aid) == {}


def test_different_agents_independent(engine):
    aid1 = AgentID()
    aid2 = AgentID()
    engine.registry.register_cognitive_state(aid1, "fake", FakeCogState(10))
    engine.registry.register_cognitive_state(aid2, "fake", FakeCogState(20))
    assert engine.registry.get_cognitive_state(aid1, "fake").value == 10
    assert engine.registry.get_cognitive_state(aid2, "fake").value == 20
