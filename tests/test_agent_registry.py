"""Comprehensive tests for AgentRegistry: agent lifecycle management.

This test file provides full coverage of the AgentRegistry class, including:
- Spawn validation (happy path, water tiles, out of bounds)
- Kill operations (living agents, nonexistent agents)
- Agent retrieval (living, dead, invalid types)
- Awareness loop registration/retrieval
- Memory registration/retrieval
- Planner registration/retrieval
- Death cause tracking
- Count properties
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits
from cogniarch.agents.registry import AgentRegistry
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.simulation.world import TileType
from tests.conftest import find_non_water_pos


def find_water_pos(world) -> tuple[int, int]:
    """Find a water tile position in the world."""
    for y in range(world.height):
        for x in range(world.width):
            tile = world.get_tile(x, y)
            if tile and tile.type == TileType.WATER:
                return x, y
    raise RuntimeError("No water tile found in test world")


class TestAgentRegistrySpawn:
    """Tests for AgentRegistry.spawn() method."""

    def test_spawn_creates_agent_at_valid_position(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """spawn() creates agent at valid position and registers it."""
        x, y = find_non_water_pos(engine.world)

        agent = engine.registry.spawn(profile, x, y)

        assert agent.x == x
        assert agent.y == y
        assert agent.agent_id == profile.agent_id
        assert agent.profile == profile
        assert agent.alive is True
        assert agent in engine.registry.living_agents()
        assert engine.registry.count_living == 1

    def test_spawn_places_agent_on_world_tile(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """spawn() places agent on world tile occupants."""
        x, y = find_non_water_pos(engine.world)

        engine.registry.spawn(profile, x, y)

        tile = engine.world.get_tile(x, y)
        assert tile is not None
        assert profile.agent_id in tile.occupants

    def test_spawn_with_custom_color(self, engine: SimulationEngine, profile: AgentProfile):
        """spawn() respects custom color parameter."""
        x, y = find_non_water_pos(engine.world)

        agent = engine.registry.spawn(profile, x, y, color="red")

        assert agent.color == "red"

    def test_spawn_raises_valueerror_for_water_tile(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """spawn() raises ValueError when spawning on water tile."""
        x, y = find_water_pos(engine.world)

        with pytest.raises(ValueError, match="water tile"):
            engine.registry.spawn(profile, x, y)

    def test_spawn_raises_valueerror_for_out_of_bounds_negative(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """spawn() raises ValueError for negative coordinates."""
        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, -1, 0)

        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, 0, -1)

        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, -1, -1)

    def test_spawn_raises_valueerror_for_out_of_bounds_too_large(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """spawn() raises ValueError for coordinates beyond world bounds."""
        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, 999, 0)

        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, 0, 999)

        with pytest.raises(ValueError, match="out of bounds"):
            engine.registry.spawn(profile, 999, 999)

    def test_spawn_multiple_agents_increments_count(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """spawn() increments count_living for each agent spawned."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"multi_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        assert engine.registry.count_living == 0

        for i, (profile, pos) in enumerate(zip(profiles, positions, strict=True)):
            engine.registry.spawn(profile, *pos)
            assert engine.registry.count_living == i + 1

        assert engine.registry.count_living == 3
        assert len(engine.registry.living_agents()) == 3


class TestAgentRegistryKill:
    """Tests for AgentRegistry.kill() method."""

    def test_kill_moves_agent_from_living_to_dead(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """kill() moves agent from living registry to dead registry."""
        x, y = find_non_water_pos(engine.world)
        agent = engine.registry.spawn(profile, x, y)

        assert engine.registry.count_living == 1
        assert engine.registry.count_dead == 0
        assert agent in engine.registry.living_agents()

        engine.registry.kill(profile.agent_id, cause="test_death")

        assert engine.registry.count_living == 0
        assert engine.registry.count_dead == 1
        assert agent not in engine.registry.living_agents()
        assert agent in engine.registry.all_agents()

    def test_kill_calls_agent_die_method(self, engine: SimulationEngine, profile: AgentProfile):
        """kill() calls agent.die() to update alive status."""
        x, y = find_non_water_pos(engine.world)
        agent = engine.registry.spawn(profile, x, y)
        assert agent.alive is True

        engine.registry.kill(profile.agent_id)

        assert agent.alive is False

    def test_kill_removes_agent_from_world_occupants(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """kill() removes agent from world tile occupants."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        tile = engine.world.get_tile(x, y)
        assert profile.agent_id in tile.occupants

        engine.registry.kill(profile.agent_id)

        assert profile.agent_id not in tile.occupants

    def test_kill_stores_death_cause(self, engine: SimulationEngine, profile: AgentProfile):
        """kill() stores the death cause for later retrieval."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        engine.registry.kill(profile.agent_id, cause="starvation")

        assert engine.registry.death_cause(profile.agent_id) == "starvation"

    def test_kill_uses_default_unknown_cause(self, engine: SimulationEngine, profile: AgentProfile):
        """kill() defaults to 'unknown' cause if not specified."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        engine.registry.kill(profile.agent_id)

        assert engine.registry.death_cause(profile.agent_id) == "unknown"

    def test_kill_nonexistent_agent_is_silent_noop(self, engine: SimulationEngine):
        """kill() on nonexistent agent_id is a silent no-op."""
        nonexistent_id = AgentID("never_spawned_999")

        # Should not raise any error
        engine.registry.kill(nonexistent_id, cause="phantom")

        assert engine.registry.count_living == 0
        assert engine.registry.count_dead == 0

    def test_kill_already_dead_agent_is_noop(self, engine: SimulationEngine, profile: AgentProfile):
        """kill() on already-dead agent is a no-op."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        engine.registry.kill(profile.agent_id, cause="first_death")
        assert engine.registry.count_dead == 1

        # Kill again - should be no-op
        engine.registry.kill(profile.agent_id, cause="second_death")

        assert engine.registry.count_dead == 1
        # First death cause should be preserved
        assert engine.registry.death_cause(profile.agent_id) == "first_death"


class TestAgentRegistryGet:
    """Tests for AgentRegistry.get() method."""

    def test_get_returns_living_agent(self, engine: SimulationEngine, profile: AgentProfile):
        """get() returns living agent by AgentID."""
        x, y = find_non_water_pos(engine.world)
        spawned_agent = engine.registry.spawn(profile, x, y)

        retrieved_agent = engine.registry.get(profile.agent_id)

        assert retrieved_agent is spawned_agent
        assert retrieved_agent.agent_id == profile.agent_id

    def test_get_returns_none_for_dead_agent(self, engine: SimulationEngine, profile: AgentProfile):
        """get() returns None for dead agent (only searches living)."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        engine.registry.kill(profile.agent_id)

        assert engine.registry.get(profile.agent_id) is None

    def test_get_returns_none_for_unknown_id(self, engine: SimulationEngine):
        """get() returns None for never-spawned agent ID."""
        unknown_id = AgentID("unknown_999")

        assert engine.registry.get(unknown_id) is None

    def test_get_returns_none_for_non_agentid_type(self, engine: SimulationEngine):
        """get() returns None when passed non-AgentID type (e.g., string)."""
        assert engine.registry.get("not_an_agentid") is None
        assert engine.registry.get(123) is None
        assert engine.registry.get(None) is None
        assert engine.registry.get(object()) is None


class TestAgentRegistryListMethods:
    """Tests for AgentRegistry.living_agents() and all_agents()."""

    def test_living_agents_returns_empty_list_initially(self, engine: SimulationEngine):
        """living_agents() returns empty list when no agents spawned."""
        assert engine.registry.living_agents() == []

    def test_living_agents_returns_only_living(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """living_agents() excludes dead agents."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"living_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        for profile, pos in zip(profiles, positions, strict=True):
            engine.registry.spawn(profile, *pos)

        # Kill one agent
        engine.registry.kill(profiles[1].agent_id)

        living = engine.registry.living_agents()
        living_ids = [a.agent_id for a in living]

        assert len(living) == 2
        assert profiles[0].agent_id in living_ids
        assert profiles[2].agent_id in living_ids
        assert profiles[1].agent_id not in living_ids

    def test_all_agents_returns_living_and_dead(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """all_agents() includes both living and dead agents."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"all_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        for profile, pos in zip(profiles, positions, strict=True):
            engine.registry.spawn(profile, *pos)

        engine.registry.kill(profiles[1].agent_id)

        all_agents = engine.registry.all_agents()
        all_ids = [a.agent_id for a in all_agents]

        assert len(all_agents) == 3
        assert profiles[0].agent_id in all_ids
        assert profiles[1].agent_id in all_ids
        assert profiles[2].agent_id in all_ids

    def test_all_agents_returns_empty_initially(self, engine: SimulationEngine):
        """all_agents() returns empty list when no agents exist."""
        assert engine.registry.all_agents() == []


class TestAgentRegistryAwarenessLoop:
    """Tests for awareness loop registration and retrieval."""

    def test_register_and_get_awareness_loop_roundtrip(
        self, engine: SimulationEngine, agent_id: AgentID
    ):
        """register_awareness_loop() and get_awareness_loop() roundtrip."""
        mock_loop = MagicMock(name="AwarenessLoop")

        engine.registry.register_awareness_loop(agent_id, mock_loop)
        retrieved = engine.registry.get_awareness_loop(agent_id)

        assert retrieved is mock_loop

    def test_get_awareness_loop_returns_none_for_unregistered(self, engine: SimulationEngine):
        """get_awareness_loop() returns None for unregistered agent."""
        unknown_id = AgentID("never_registered")

        assert engine.registry.get_awareness_loop(unknown_id) is None

    def test_get_awareness_loop_returns_none_for_non_agentid(self, engine: SimulationEngine):
        """get_awareness_loop() returns None for non-AgentID type."""
        assert engine.registry.get_awareness_loop("not_an_id") is None
        assert engine.registry.get_awareness_loop(123) is None
        assert engine.registry.get_awareness_loop(None) is None

    def test_awareness_loop_persists_after_agent_death(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """Awareness loop registration persists even after agent death."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        mock_loop = MagicMock(name="AwarenessLoop")
        engine.registry.register_awareness_loop(profile.agent_id, mock_loop)

        engine.registry.kill(profile.agent_id)

        # Loop should still be retrievable after death
        assert engine.registry.get_awareness_loop(profile.agent_id) is mock_loop


class TestAgentRegistryMemory:
    """Tests for memory registration and retrieval."""

    def test_register_and_get_memory_roundtrip(self, engine: SimulationEngine, agent_id: AgentID):
        """register_memory() and get_memory() roundtrip."""
        mock_episodic = MagicMock(name="EpisodicMemory")
        mock_social = MagicMock(name="SocialMemory")

        engine.registry.register_memory(agent_id, mock_episodic, mock_social)
        retrieved = engine.registry.get_memory(agent_id)

        assert retrieved is not None
        assert retrieved[0] is mock_episodic
        assert retrieved[1] is mock_social

    def test_get_memory_returns_none_for_unregistered(self, engine: SimulationEngine):
        """get_memory() returns None for unregistered agent."""
        unknown_id = AgentID("no_memory")

        assert engine.registry.get_memory(unknown_id) is None

    def test_get_memory_returns_none_for_non_agentid(self, engine: SimulationEngine):
        """get_memory() returns None for non-AgentID type."""
        assert engine.registry.get_memory("not_an_id") is None
        assert engine.registry.get_memory(456) is None
        assert engine.registry.get_memory(None) is None

    def test_memory_persists_after_agent_death(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """Memory registration persists after agent death."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        mock_episodic = MagicMock(name="EpisodicMemory")
        mock_social = MagicMock(name="SocialMemory")
        engine.registry.register_memory(profile.agent_id, mock_episodic, mock_social)

        engine.registry.kill(profile.agent_id)

        # Memory should still be retrievable
        retrieved = engine.registry.get_memory(profile.agent_id)
        assert retrieved is not None
        assert retrieved[0] is mock_episodic
        assert retrieved[1] is mock_social


class TestAgentRegistryPlanner:
    """Tests for planner registration and retrieval."""

    def test_register_and_get_planner_roundtrip(self, engine: SimulationEngine, agent_id: AgentID):
        """register_planner() and get_planner() roundtrip."""
        mock_planner = MagicMock(name="HierarchicalPlanner")

        engine.registry.register_planner(agent_id, mock_planner)
        retrieved = engine.registry.get_planner(agent_id)

        assert retrieved is mock_planner

    def test_get_planner_returns_none_for_unregistered(self, engine: SimulationEngine):
        """get_planner() returns None for unregistered agent."""
        unknown_id = AgentID("no_planner")

        assert engine.registry.get_planner(unknown_id) is None

    def test_get_planner_returns_none_for_non_agentid(self, engine: SimulationEngine):
        """get_planner() returns None for non-AgentID type."""
        assert engine.registry.get_planner("not_an_id") is None
        assert engine.registry.get_planner(789) is None
        assert engine.registry.get_planner(None) is None
        assert engine.registry.get_planner([]) is None

    def test_planner_persists_after_agent_death(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """Planner registration persists after agent death."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        mock_planner = MagicMock(name="HierarchicalPlanner")
        engine.registry.register_planner(profile.agent_id, mock_planner)

        engine.registry.kill(profile.agent_id)

        # Planner should still be retrievable
        assert engine.registry.get_planner(profile.agent_id) is mock_planner


class TestAgentRegistryDeathCause:
    """Tests for death_cause() method."""

    def test_death_cause_returns_stored_cause(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """death_cause() returns the cause specified in kill()."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        engine.registry.kill(profile.agent_id, cause="starvation")

        assert engine.registry.death_cause(profile.agent_id) == "starvation"

    def test_death_cause_returns_unknown_for_never_spawned(self, engine: SimulationEngine):
        """death_cause() returns 'unknown' for agent that was never spawned."""
        unknown_id = AgentID("phantom_agent")

        assert engine.registry.death_cause(unknown_id) == "unknown"

    def test_death_cause_returns_unknown_for_living_agent(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """death_cause() returns 'unknown' for still-living agent."""
        x, y = find_non_water_pos(engine.world)
        engine.registry.spawn(profile, x, y)

        # Agent is alive, no death cause
        assert engine.registry.death_cause(profile.agent_id) == "unknown"

    def test_death_cause_tracks_multiple_agents(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """death_cause() correctly tracks causes for multiple agents."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"death_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        for profile, pos in zip(profiles, positions, strict=True):
            engine.registry.spawn(profile, *pos)

        engine.registry.kill(profiles[0].agent_id, cause="starvation")
        engine.registry.kill(profiles[1].agent_id, cause="dehydration")
        engine.registry.kill(profiles[2].agent_id, cause="injury")

        assert engine.registry.death_cause(profiles[0].agent_id) == "starvation"
        assert engine.registry.death_cause(profiles[1].agent_id) == "dehydration"
        assert engine.registry.death_cause(profiles[2].agent_id) == "injury"


class TestAgentRegistryCountProperties:
    """Tests for count_living and count_dead properties."""

    def test_count_properties_start_at_zero(self, engine: SimulationEngine):
        """count_living and count_dead both start at 0."""
        assert engine.registry.count_living == 0
        assert engine.registry.count_dead == 0

    def test_count_living_increments_with_spawns(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """count_living increments with each spawn."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"count_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        for i, (profile, pos) in enumerate(zip(profiles, positions, strict=True)):
            engine.registry.spawn(profile, *pos)
            assert engine.registry.count_living == i + 1
            assert engine.registry.count_dead == 0

    def test_count_dead_increments_with_kills(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """count_dead increments and count_living decrements with kills."""
        positions = [find_non_water_pos(engine.world) for _ in range(3)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"kill_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(3)
        ]

        for profile, pos in zip(profiles, positions, strict=True):
            engine.registry.spawn(profile, *pos)

        assert engine.registry.count_living == 3
        assert engine.registry.count_dead == 0

        engine.registry.kill(profiles[0].agent_id)
        assert engine.registry.count_living == 2
        assert engine.registry.count_dead == 1

        engine.registry.kill(profiles[1].agent_id)
        assert engine.registry.count_living == 1
        assert engine.registry.count_dead == 2

        engine.registry.kill(profiles[2].agent_id)
        assert engine.registry.count_living == 0
        assert engine.registry.count_dead == 3

    def test_count_properties_reflect_mixed_operations(
        self, engine: SimulationEngine, traits: PersonalityTraits
    ):
        """count properties correctly track mixed spawn/kill operations."""
        positions = [find_non_water_pos(engine.world) for _ in range(5)]
        profiles = [
            AgentProfile(
                agent_id=AgentID(f"mixed_{i:03d}"),
                name=f"Agent_{i}",
                archetype="survivalist",
                traits=traits,
            )
            for i in range(5)
        ]

        # Spawn 3
        for i in range(3):
            engine.registry.spawn(profiles[i], *positions[i])

        assert engine.registry.count_living == 3
        assert engine.registry.count_dead == 0

        # Kill 2
        engine.registry.kill(profiles[0].agent_id)
        engine.registry.kill(profiles[1].agent_id)

        assert engine.registry.count_living == 1
        assert engine.registry.count_dead == 2

        # Spawn 2 more
        engine.registry.spawn(profiles[3], *positions[3])
        engine.registry.spawn(profiles[4], *positions[4])

        assert engine.registry.count_living == 3
        assert engine.registry.count_dead == 2

        # Kill all living
        engine.registry.kill(profiles[2].agent_id)
        engine.registry.kill(profiles[3].agent_id)
        engine.registry.kill(profiles[4].agent_id)

        assert engine.registry.count_living == 0
        assert engine.registry.count_dead == 5


class TestAgentRegistryEdgeCases:
    """Edge cases and integration scenarios."""

    def test_registry_initialized_with_engine(self, config: SimulationConfig):
        """AgentRegistry is properly initialized when engine is created."""
        engine = SimulationEngine(config)
        registry = engine.registry

        assert isinstance(registry, AgentRegistry)
        assert registry.count_living == 0
        assert registry.count_dead == 0
        assert registry.living_agents() == []
        assert registry.all_agents() == []

    def test_multiple_registrations_overwrite_previous(
        self, engine: SimulationEngine, agent_id: AgentID
    ):
        """Registering awareness/memory/planner multiple times overwrites."""
        loop1 = MagicMock(name="Loop1")
        loop2 = MagicMock(name="Loop2")

        engine.registry.register_awareness_loop(agent_id, loop1)
        assert engine.registry.get_awareness_loop(agent_id) is loop1

        engine.registry.register_awareness_loop(agent_id, loop2)
        assert engine.registry.get_awareness_loop(agent_id) is loop2

    def test_spawn_and_kill_with_all_subsystems_registered(
        self, engine: SimulationEngine, profile: AgentProfile
    ):
        """Comprehensive test: spawn, register all subsystems, then kill."""
        x, y = find_non_water_pos(engine.world)
        agent = engine.registry.spawn(profile, x, y)

        # Register all subsystems
        mock_loop = MagicMock(name="AwarenessLoop")
        mock_episodic = MagicMock(name="EpisodicMemory")
        mock_social = MagicMock(name="SocialMemory")
        mock_planner = MagicMock(name="Planner")

        engine.registry.register_awareness_loop(profile.agent_id, mock_loop)
        engine.registry.register_memory(profile.agent_id, mock_episodic, mock_social)
        engine.registry.register_planner(profile.agent_id, mock_planner)

        # Verify all registered
        assert engine.registry.get_awareness_loop(profile.agent_id) is mock_loop
        assert engine.registry.get_memory(profile.agent_id) == (mock_episodic, mock_social)
        assert engine.registry.get_planner(profile.agent_id) is mock_planner

        # Kill the agent
        engine.registry.kill(profile.agent_id, cause="comprehensive_test")

        # Agent should be dead but subsystems still accessible
        assert agent.alive is False
        assert engine.registry.get(profile.agent_id) is None
        assert engine.registry.get_awareness_loop(profile.agent_id) is mock_loop
        assert engine.registry.get_memory(profile.agent_id) == (mock_episodic, mock_social)
        assert engine.registry.get_planner(profile.agent_id) is mock_planner
        assert engine.registry.death_cause(profile.agent_id) == "comprehensive_test"
