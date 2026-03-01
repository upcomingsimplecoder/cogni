"""Integration tests for reproduction system.

Tests that offspring are properly created, wired into the simulation,
and participate in the tick loop.
"""

import pytest

from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.simulation.entities import Agent


class TestAddAgentMethod:
    """Test SimulationEngine.add_agent() method."""

    def test_add_agent_increases_living_count(self):
        """New agent should increase living count."""
        config = SimulationConfig(num_agents=0, evolution_enabled=False)
        engine = SimulationEngine(config)

        initial_count = engine.registry.count_living

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        agent = engine.add_agent(profile, 10, 10)

        assert engine.registry.count_living == initial_count + 1
        assert agent.alive
        assert agent.x == 10
        assert agent.y == 10

    def test_add_agent_has_awareness_loop(self):
        """New agent should have awareness loop registered."""
        config = SimulationConfig(num_agents=0, evolution_enabled=False)
        engine = SimulationEngine(config)

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        agent = engine.add_agent(profile, 10, 10)

        loop = engine.registry.get_awareness_loop(agent.agent_id)
        assert loop is not None
        assert loop.agent == agent

    def test_add_agent_has_memory(self):
        """New agent should have episodic and social memory."""
        config = SimulationConfig(num_agents=0, evolution_enabled=False)
        engine = SimulationEngine(config)

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        agent = engine.add_agent(profile, 10, 10)

        memory = engine.registry.get_memory(agent.agent_id)
        assert memory is not None
        episodic, social = memory
        assert episodic is not None
        assert social is not None

    def test_add_agent_registered_with_language_engine(self):
        """New agent should be registered with language engine if enabled."""
        config = SimulationConfig(
            num_agents=0, evolution_enabled=False, language_enabled=True
        )
        engine = SimulationEngine(config)

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        agent = engine.add_agent(profile, 10, 10)

        assert str(agent.agent_id) in engine.language_engine._lexicons

    def test_add_agent_wraps_tom_strategy(self):
        """New agent should have ToM strategy wrapper if enabled."""
        config = SimulationConfig(
            num_agents=0, evolution_enabled=False, theory_of_mind_enabled=True
        )
        engine = SimulationEngine(config)

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        agent = engine.add_agent(profile, 10, 10)

        loop = engine.registry.get_awareness_loop(agent.agent_id)
        assert loop is not None

        from cogniarch.cognition.strategies.tom_strategy import TheoryOfMindStrategy

        assert isinstance(loop.strategy, TheoryOfMindStrategy)

    def test_add_agent_on_water_raises(self):
        """Adding agent on water tile should raise ValueError."""
        config = SimulationConfig(num_agents=0, evolution_enabled=False)
        engine = SimulationEngine(config)

        # Find water tile
        from cogniarch.simulation.world import TileType

        water_x, water_y = None, None
        for y in range(engine.world.height):
            for x in range(engine.world.width):
                tile = engine.world.get_tile(x, y)
                if tile and tile.type == TileType.WATER:
                    water_x, water_y = x, y
                    break
            if water_x is not None:
                break

        if water_x is None:
            pytest.skip("No water tiles in world")

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        with pytest.raises(ValueError, match="water tile"):
            engine.add_agent(profile, water_x, water_y)

    def test_add_agent_out_of_bounds_raises(self):
        """Adding agent out of bounds should raise ValueError."""
        config = SimulationConfig(num_agents=0, evolution_enabled=False)
        engine = SimulationEngine(config)

        profile = AgentProfile(
            agent_id=AgentID(),
            name="test_offspring",
            archetype="survivalist",
            traits=PersonalityTraits(),
        )

        with pytest.raises(ValueError, match="out of bounds"):
            engine.add_agent(profile, 999, 999)


class TestOffspringIntegration:
    """Test that offspring created by PopulationManager appear in simulation."""

    def test_offspring_appear_in_simulation(self):
        """Offspring should be fully wired and participate in tick loop."""
        config = SimulationConfig(
            num_agents=1,
            evolution_enabled=True,
            min_reproduction_age=0,  # Allow immediate reproduction
            reproduction_fitness_threshold=0.0,  # No fitness requirement
            max_population=5,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        initial_count = engine.registry.count_living

        # Boost parent fitness
        parent = engine.registry.living_agents()[0]
        parent.needs.hunger = 100
        parent.needs.thirst = 100
        parent.needs.energy = 100
        parent.needs.health = 100
        parent.ticks_alive = 100

        # Run ticks until reproduction occurs
        max_attempts = 200
        offspring_born = False
        for _ in range(max_attempts):
            engine.step_all()
            if engine.registry.count_living > initial_count:
                offspring_born = True
                break

        assert offspring_born, "No offspring born after 200 ticks"

        # Verify offspring is properly wired
        agents = engine.registry.living_agents()
        offspring = [a for a in agents if a.agent_id != parent.agent_id][0]

        # Has awareness loop
        loop = engine.registry.get_awareness_loop(offspring.agent_id)
        assert loop is not None

        # Has memory
        memory = engine.registry.get_memory(offspring.agent_id)
        assert memory is not None

        # Participates in tick loop (should produce an action)
        record = engine.step_all()
        offspring_records = [r for r in record.agent_records if r.agent_id == offspring.agent_id]
        assert len(offspring_records) == 1
        assert offspring_records[0].action is not None

    def test_offspring_inherit_thresholds(self):
        """Offspring should inherit decision thresholds from parent."""
        config = SimulationConfig(
            num_agents=1,
            evolution_enabled=True,
            min_reproduction_age=0,
            reproduction_fitness_threshold=0.0,
            max_population=5,
            threshold_learning_enabled=True,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        parent = engine.registry.living_agents()[0]
        parent.needs.hunger = 100
        parent.needs.thirst = 100
        parent.needs.energy = 100
        parent.needs.health = 100
        parent.ticks_alive = 100

        # Modify parent thresholds
        loop = engine.registry.get_awareness_loop(parent.agent_id)
        from cogniarch.awareness.architecture import unwrap_to_personality

        personality = unwrap_to_personality(loop.strategy)
        if personality and hasattr(personality, "thresholds"):
            personality.thresholds.flee_threat = 0.999  # Distinctive value

        # Force reproduction
        initial_count = engine.registry.count_living
        for _ in range(200):
            engine.step_all()
            if engine.registry.count_living > initial_count:
                break

        if engine.registry.count_living == initial_count:
            pytest.skip("Reproduction did not occur")

        # Get offspring
        agents = engine.registry.living_agents()
        offspring = [a for a in agents if a.agent_id != parent.agent_id][0]

        # Check threshold inheritance
        offspring_loop = engine.registry.get_awareness_loop(offspring.agent_id)
        offspring_personality = unwrap_to_personality(offspring_loop.strategy)
        if offspring_personality and hasattr(offspring_personality, "thresholds"):
            # Should be close to parent value (with mutation)
            assert abs(offspring_personality.thresholds.flee_threat - 0.999) < 0.2

    def test_offspring_skip_water_spawn(self):
        """Offspring spawning on water should be skipped without crash."""
        config = SimulationConfig(
            num_agents=1,
            evolution_enabled=True,
            min_reproduction_age=0,
            reproduction_fitness_threshold=0.0,
            max_population=5,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        parent = engine.registry.living_agents()[0]

        # Find water tile and move parent adjacent
        from cogniarch.simulation.world import TileType

        water_x, water_y = None, None
        for y in range(engine.world.height):
            for x in range(engine.world.width):
                tile = engine.world.get_tile(x, y)
                if tile and tile.type == TileType.WATER:
                    # Check adjacent tiles for land
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        adj_tile = engine.world.get_tile(x + dx, y + dy)
                        if adj_tile and adj_tile.type != TileType.WATER:
                            parent.x = x + dx
                            parent.y = y + dy
                            water_x, water_y = x, y
                            break
                if water_x is not None:
                    break
            if water_x is not None:
                break

        if water_x is None:
            pytest.skip("No suitable water tile found")

        parent.needs.hunger = 100
        parent.needs.thirst = 100
        parent.needs.energy = 100
        parent.needs.health = 100
        parent.ticks_alive = 100

        # Run reproduction attempts (should not crash)
        for _ in range(100):
            try:
                engine.step_all()
            except ValueError:
                pytest.fail("ValueError raised during reproduction near water")

        # Simulation should still be running
        assert engine.registry.count_living >= 1


class TestReproductionBounds:
    """Test that reproduction respects world bounds."""

    def test_reproduction_near_edge_does_not_crash(self):
        """Reproducing near world edge should not crash."""
        config = SimulationConfig(
            num_agents=1,
            evolution_enabled=True,
            min_reproduction_age=0,
            reproduction_fitness_threshold=0.0,
            max_population=5,
            world_width=32,
            world_height=32,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        parent = engine.registry.living_agents()[0]

        # Move parent to edge
        parent.x = 1
        parent.y = 1

        parent.needs.hunger = 100
        parent.needs.thirst = 100
        parent.needs.energy = 100
        parent.needs.health = 100
        parent.ticks_alive = 100

        # Run reproduction attempts (should not crash)
        for _ in range(100):
            try:
                engine.step_all()
            except (ValueError, IndexError):
                pytest.fail("Exception raised during reproduction near edge")

        # Simulation should still be running
        assert engine.registry.count_living >= 1
