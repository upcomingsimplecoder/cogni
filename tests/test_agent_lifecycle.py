"""Tests for agent lifecycle including spawn, death, memory, and planner registration."""

from __future__ import annotations

import pytest

from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits
from cogniarch.config import SimulationConfig
from cogniarch.planning.planner import HierarchicalPlanner
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import find_non_water_pos, spawn_test_agent


def test_agent_spawn_and_kill(engine):
    """Test basic agent spawn and kill functionality."""
    # Spawn an agent
    agent = spawn_test_agent(engine, name="spawn_test")

    # Verify agent is registered
    assert engine.registry.get(agent.agent_id) is not None
    assert engine.registry.count_living == 1
    assert engine.registry.count_dead == 0

    # Kill the agent
    engine.registry.kill(agent.agent_id, cause="test")

    # Verify agent is marked as dead
    assert engine.registry.get(agent.agent_id) is None
    assert engine.registry.count_living == 0
    assert engine.registry.count_dead == 1
    assert engine.registry.death_cause(agent.agent_id) == "test"


def test_memory_registration(engine):
    """Test that memory systems can be registered and retrieved."""
    from cogniarch.memory.episodic import EpisodicMemory
    from cogniarch.memory.social import SocialMemory

    # Spawn an agent
    agent = spawn_test_agent(engine, name="memory_test")

    # Create memory systems
    episodic = EpisodicMemory()
    social = SocialMemory()

    # Register memory
    engine.registry.register_memory(agent.agent_id, episodic, social)

    # Retrieve memory
    memory_tuple = engine.registry.get_memory(agent.agent_id)
    assert memory_tuple is not None
    ep, soc = memory_tuple
    assert ep is episodic
    assert soc is social


def test_memory_registration_none_for_unregistered(engine):
    """Test that get_memory returns None for unregistered agents."""
    agent_id = AgentID("nonexistent")
    memory = engine.registry.get_memory(agent_id)
    assert memory is None


def test_planner_registration(engine):
    """Test that planners can be registered and retrieved."""
    # Spawn an agent
    agent = spawn_test_agent(engine, name="planner_test")

    # Create a planner
    planner = HierarchicalPlanner(str(agent.agent_id))

    # Register planner
    engine.registry.register_planner(agent.agent_id, planner)

    # Retrieve planner
    retrieved = engine.registry.get_planner(agent.agent_id)
    assert retrieved is not None
    assert retrieved is planner
    assert retrieved.agent_id == str(agent.agent_id)


def test_planner_registration_none_for_unregistered(engine):
    """Test that get_planner returns None for unregistered agents."""
    agent_id = AgentID("nonexistent")
    planner = engine.registry.get_planner(agent_id)
    assert planner is None


def test_planner_registration_survives_across_ticks(engine):
    """Test that planner registration persists across simulation ticks."""
    # Setup multi-agent simulation
    engine.setup_multi_agent()

    # Spawn an agent
    agent = spawn_test_agent(engine, name="persistence_test")

    # Create and register planner
    planner = HierarchicalPlanner(str(agent.agent_id))
    engine.registry.register_planner(agent.agent_id, planner)

    # Run a few ticks
    for _ in range(3):
        engine.step_all()

    # Verify planner is still registered
    retrieved = engine.registry.get_planner(agent.agent_id)
    assert retrieved is not None
    assert retrieved is planner


def test_multiple_planners_independent(engine):
    """Test that multiple agents can have independent planners."""
    # Spawn multiple agents
    agent1 = spawn_test_agent(engine, name="agent1")
    agent2 = spawn_test_agent(engine, name="agent2")

    # Create separate planners
    planner1 = HierarchicalPlanner(str(agent1.agent_id))
    planner2 = HierarchicalPlanner(str(agent2.agent_id))

    # Register both
    engine.registry.register_planner(agent1.agent_id, planner1)
    engine.registry.register_planner(agent2.agent_id, planner2)

    # Verify they're independent
    assert engine.registry.get_planner(agent1.agent_id) is planner1
    assert engine.registry.get_planner(agent2.agent_id) is planner2
    assert planner1 is not planner2


def test_get_planner_with_invalid_type(engine):
    """Test that get_planner returns None for non-AgentID types."""
    # Should handle invalid types gracefully
    assert engine.registry.get_planner("not_an_agent_id") is None
    assert engine.registry.get_planner(123) is None
    assert engine.registry.get_planner(None) is None
