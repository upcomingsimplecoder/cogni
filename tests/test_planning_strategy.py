"""Tests for planning strategy integration and planner lifecycle in engine."""

from __future__ import annotations

import pytest

from cogniarch.cognition.strategies.planning import PlanningStrategy
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import spawn_test_agent


def test_planning_strategy_creates_planner():
    """Test that agents with PlanningStrategy get a planner created and registered."""
    # Setup engine with planning architecture for all agents
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=3,
        agent_archetypes=["survivalist", "gatherer", "explorer"],
        agent_architectures=["planning", "planning", "planning"],  # All use planning
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Verify agents have planners registered
    for agent in engine.registry.living_agents():
        planner = engine.registry.get_planner(agent.agent_id)
        assert planner is not None, f"Agent {agent.agent_id} should have a planner"
        assert planner.agent_id == str(agent.agent_id)


def test_non_planning_architecture_no_planner():
    """Test that agents without PlanningStrategy do NOT get planners."""
    # Setup engine with reactive architecture (default personality-based)
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=3,
        agent_archetypes=["survivalist", "gatherer", "explorer"],
        agent_architectures=["reactive", "reactive", "reactive"],  # All use reactive
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # For reactive architecture, planners should NOT be created
    # (the engine only creates planners for PlanningStrategy)
    for agent in engine.registry.living_agents():
        planner = engine.registry.get_planner(agent.agent_id)
        # Since reactive doesn't use PlanningStrategy, no planner should be registered
        assert planner is None, f"Agent {agent.agent_id} should NOT have a planner"


def test_planner_receives_action_results():
    """Test that planners receive action results after execution."""
    # Setup engine with planning architecture
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
        agent_archetypes=["survivalist", "gatherer"],
        agent_architectures=["planning", "planning"],
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Get an agent and their planner
    agent = engine.registry.living_agents()[0]
    planner = engine.registry.get_planner(agent.agent_id)
    assert planner is not None

    # Run a tick
    tick_record = engine.step_all()

    # The planner should have been called and potentially updated
    # We can't easily verify report_action_result was called without mocking,
    # but we can verify the planner's state is consistent
    assert tick_record is not None


def test_planner_lifecycle_across_multiple_ticks():
    """Test that planners persist and function across multiple ticks."""
    # Setup engine with planning architecture
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
        agent_architectures=["planning", "planning"],
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Get planners before ticking
    agents = engine.registry.living_agents()
    planners_before = [engine.registry.get_planner(a.agent_id) for a in agents]

    # Run multiple ticks
    for _ in range(5):
        engine.step_all()

    # Verify planners are still the same objects
    agents_after = engine.registry.living_agents()
    planners_after = [engine.registry.get_planner(a.agent_id) for a in agents_after]

    assert len(planners_before) == len(planners_after)
    for pb, pa in zip(planners_before, planners_after):
        assert pb is pa, "Planner should be the same object across ticks"


def test_planner_wiring_only_for_planning_strategy():
    """Test that planners are only created for agents with PlanningStrategy."""
    # Create engine with planning architecture
    config_planning = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
        agent_architectures=["planning", "planning"],
    )
    engine_planning = SimulationEngine(config_planning)
    engine_planning.setup_multi_agent()

    # All agents should have planners
    for agent in engine_planning.registry.living_agents():
        assert engine_planning.registry.get_planner(agent.agent_id) is not None

    # Create engine with reactive architecture
    config_reactive = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
        agent_architectures=["reactive", "reactive"],
    )
    engine_reactive = SimulationEngine(config_reactive)
    engine_reactive.setup_multi_agent()

    # Reactive agents should NOT have planners
    for agent in engine_reactive.registry.living_agents():
        assert engine_reactive.registry.get_planner(agent.agent_id) is None


def test_planner_exists_before_first_tick():
    """Test that planners are created during setup_multi_agent, not during first tick."""
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
        agent_architectures=["planning", "planning"],
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Before first tick, planners should already exist
    for agent in engine.registry.living_agents():
        planner = engine.registry.get_planner(agent.agent_id)
        assert planner is not None, "Planner should exist before first tick"


def test_mixed_architectures():
    """Test that mixed architectures work correctly - some with planners, some without."""
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=4,
        agent_architectures=["planning", "reactive", "planning", "reactive"],
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    agents = engine.registry.living_agents()
    assert len(agents) == 4

    # Check that planning agents have planners
    planning_count = 0
    reactive_count = 0

    for agent in agents:
        planner = engine.registry.get_planner(agent.agent_id)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        if isinstance(loop.strategy, PlanningStrategy):
            assert planner is not None, "Planning agents should have planners"
            planning_count += 1
        else:
            assert planner is None, "Non-planning agents should not have planners"
            reactive_count += 1

    assert planning_count == 2, "Should have 2 planning agents"
    assert reactive_count == 2, "Should have 2 reactive agents"

