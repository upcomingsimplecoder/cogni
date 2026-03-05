"""Tests for SimulationEngine setup_multi_agent behavior.

Tests agent spawning, feature flag gates, mixed architectures,
LLM strategy override, and awareness loop registration.
"""

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


class TestEngineSetup:
    """Test engine setup and initialization."""

    def test_spawns_correct_number_of_agents(self):
        """setup_multi_agent spawns num_agents agents."""
        config = SimulationConfig(
            world_width=32, world_height=32, seed=42, num_agents=5,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        assert len(engine.agents) == 5
        assert engine.registry.count_living == 5

    def test_agents_have_awareness_loops(self, engine):
        """All spawned agents have awareness loops registered."""
        engine.setup_multi_agent()

        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            assert loop.strategy is not None

    def test_tom_lazy_init_when_enabled(self):
        """Theory of Mind wraps strategies when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            theory_of_mind_enabled=True,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            # ToM wraps the inner strategy
            assert type(loop.strategy).__name__ in ("TheoryOfMindStrategy", "MetacognitiveStrategy")

    def test_tom_not_initialized_when_disabled(self):
        """Theory of Mind not initialized when disabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            theory_of_mind_enabled=False,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            # Should be ReactiveStrategy (default) without ToM wrapper
            strategy_name = type(loop.strategy).__name__
            assert strategy_name in ("ReactiveStrategy", "PersonalityStrategy")
            assert "TheoryOfMind" not in strategy_name

    def test_coalitions_lazy_init_when_enabled(self):
        """Coalition manager initialized when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            coalitions_enabled=True,
        )
        engine = SimulationEngine(config)

        assert engine.coalition_manager is not None

    def test_coalitions_not_initialized_when_disabled(self):
        """Coalition manager is None when disabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            coalitions_enabled=False,
        )
        engine = SimulationEngine(config)

        assert engine.coalition_manager is None

    def test_evolution_lazy_init_when_enabled(self):
        """Population manager initialized when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            evolution_enabled=True,
        )
        engine = SimulationEngine(config)

        assert engine.population_manager is not None
        assert engine.lineage_tracker is not None

    def test_evolution_not_initialized_when_disabled(self):
        """Population manager is None when disabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            evolution_enabled=False,
        )
        engine = SimulationEngine(config)

        assert engine.population_manager is None
        assert engine.lineage_tracker is None

    def test_metacognition_lazy_init_when_enabled(self):
        """Metacognition engine initialized when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            metacognition_enabled=True,
        )
        engine = SimulationEngine(config)

        assert engine.metacognition_engine is not None
        assert engine.metacognition_analyzer is not None

    def test_metacognition_not_initialized_when_disabled(self):
        """Metacognition engine is None when disabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            metacognition_enabled=False,
        )
        engine = SimulationEngine(config)

        assert engine.metacognition_engine is None
        assert engine.metacognition_analyzer is None

    def test_language_lazy_init_when_enabled(self):
        """Language engine initialized when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            language_enabled=True,
        )
        engine = SimulationEngine(config)

        assert engine.language_engine is not None
        assert engine.language_analyzer is not None

    def test_language_not_initialized_when_disabled(self):
        """Language engine is None when disabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=2,
            language_enabled=False,
        )
        engine = SimulationEngine(config)

        assert engine.language_engine is None
        assert engine.language_analyzer is None

    def test_mixed_architectures(self):
        """Agents can be spawned with different architectures."""
        config = SimulationConfig(
            world_width=32, world_height=32, seed=42, num_agents=3,
            agent_archetypes=["gatherer", "explorer", "diplomat"],
            agent_architectures=["reactive", "planning", "cautious"],
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        assert len(engine.agents) == 3
        # Verify different archetypes
        archetypes = [a.profile.archetype for a in engine.agents]
        assert "gatherer" in archetypes
        assert "explorer" in archetypes
        assert "diplomat" in archetypes

    def test_llm_strategy_override(self):
        """LLM strategy overrides default when enabled."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=1,
            llm_strategy_enabled=True,
            llm_base_url="http://localhost:11434",
            llm_model="llama3.2:1b",
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        agent = engine.agents[0]
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        assert loop is not None
        # LLMStrategy should be the inner-most strategy
        strategy_name = type(loop.strategy).__name__
        assert "LLM" in strategy_name or hasattr(loop.strategy, "_inner_strategy")

    def test_agents_spawn_near_each_other(self):
        """Agents spawn within spawn_radius of center point."""
        config = SimulationConfig(
            world_width=64, world_height=64, seed=42, num_agents=10,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        positions = [(a.x, a.y) for a in engine.agents]
        # Calculate bounding box
        min_x = min(x for x, _ in positions)
        max_x = max(x for x, _ in positions)
        min_y = min(y for _, y in positions)
        max_y = max(y for _, y in positions)

        # Spawn radius is 10, so max spread should be ~20
        assert max_x - min_x <= 25
        assert max_y - min_y <= 25

    def test_agents_not_on_water(self):
        """Agents spawn on non-water tiles."""
        config = SimulationConfig(
            world_width=32, world_height=32, seed=42, num_agents=5,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        from cogniarch.simulation.world import TileType
        for agent in engine.agents:
            tile = engine.world.get_tile(agent.x, agent.y)
            assert tile is not None
            assert tile.type != TileType.WATER

    def test_agents_have_profiles(self, engine):
        """All spawned agents have profiles."""
        engine.setup_multi_agent()

        for agent in engine.agents:
            assert agent.profile is not None
            assert agent.profile.name is not None
            assert agent.profile.archetype is not None
            assert agent.profile.traits is not None

    def test_agents_have_memory(self, engine):
        """All spawned agents have episodic and social memory."""
        engine.setup_multi_agent()

        for agent in engine.agents:
            memory = engine.registry.get_memory(agent.agent_id)
            assert memory is not None
            episodic, social = memory
            assert episodic is not None
            assert social is not None

    def test_legacy_mode_single_agent(self, engine):
        """setup_legacy_mode creates single agent at center (deprecated)."""
        engine.setup_legacy_mode()  # Using deprecated method intentionally for testing

        assert engine._legacy_agent is not None
        assert engine.agent is not None
        # Should be at center of world
        assert engine.agent.x == engine.config.world_width // 2
        assert engine.agent.y == engine.config.world_height // 2

    def test_archetype_cycling(self):
        """Archetypes cycle when num_agents > len(archetypes)."""
        config = SimulationConfig(
            world_width=32, world_height=32, seed=42, num_agents=5,
            agent_archetypes=["gatherer", "explorer"],
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        archetypes = [a.profile.archetype for a in engine.agents]
        # Should cycle: gatherer, explorer, gatherer, explorer, gatherer
        assert archetypes.count("gatherer") == 3
        assert archetypes.count("explorer") == 2
