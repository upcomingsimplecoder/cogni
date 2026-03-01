"""Tests for engine subsystem integration: verify optional modules wire correctly.

Tests that coalitions, evolution, cultural transmission, metacognition,
language, and effectiveness scoring actually execute within the tick loop
when their config flags are enabled.
"""
from __future__ import annotations

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def _make_engine(**overrides) -> SimulationEngine:
    """Create a small engine with given config overrides."""
    defaults = dict(
        world_width=16, world_height=16, seed=42,
        max_ticks=50, num_agents=3,
        agent_archetypes=["gatherer", "explorer", "diplomat"],
    )
    defaults.update(overrides)
    config = SimulationConfig(**defaults)
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine


class TestCoalitionsIntegration:
    """Coalitions wiring when coalitions_enabled=True."""

    def test_coalition_manager_created(self):
        engine = _make_engine(coalitions_enabled=True)
        assert engine.coalition_manager is not None

    def test_coalition_manager_none_when_disabled(self):
        engine = _make_engine(coalitions_enabled=False)
        assert engine.coalition_manager is None

    def test_tick_with_coalitions_does_not_crash(self):
        engine = _make_engine(coalitions_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestEvolutionIntegration:
    """Evolution wiring when evolution_enabled=True."""

    def test_population_manager_created(self):
        engine = _make_engine(evolution_enabled=True)
        assert engine.population_manager is not None

    def test_lineage_tracker_created(self):
        engine = _make_engine(evolution_enabled=True)
        assert engine.lineage_tracker is not None

    def test_tick_with_evolution_does_not_crash(self):
        engine = _make_engine(evolution_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10

    def test_lineage_records_initial_agents(self):
        engine = _make_engine(evolution_enabled=True)
        tracker = engine.lineage_tracker
        # All initial agents should be recorded as roots
        assert len(tracker._lineages) >= 3


class TestCulturalTransmissionIntegration:
    """Cultural transmission wiring when cultural_transmission_enabled=True."""

    def test_cultural_engine_created(self):
        engine = _make_engine(cultural_transmission_enabled=True)
        assert engine.cultural_engine is not None

    def test_cultural_analyzer_created(self):
        engine = _make_engine(cultural_transmission_enabled=True)
        assert engine.cultural_analyzer is not None

    def test_strategies_wrapped_with_cultural(self):
        engine = _make_engine(cultural_transmission_enabled=True)
        from cogniarch.cognition.strategies.cultural_strategy import (
            CulturallyModulatedStrategy,
        )
        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            # The outermost strategy should be CulturallyModulated
            assert isinstance(loop.strategy, CulturallyModulatedStrategy)

    def test_tick_with_cultural_does_not_crash(self):
        engine = _make_engine(cultural_transmission_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestMetacognitionIntegration:
    """Metacognition wiring when metacognition_enabled=True."""

    def test_metacognition_engine_created(self):
        engine = _make_engine(metacognition_enabled=True)
        assert engine.metacognition_engine is not None

    def test_metacognition_analyzer_created(self):
        engine = _make_engine(metacognition_enabled=True)
        assert engine.metacognition_analyzer is not None

    def test_strategies_wrapped_with_metacognitive(self):
        engine = _make_engine(metacognition_enabled=True)
        from cogniarch.cognition.strategies.metacognitive_strategy import (
            MetacognitiveStrategy,
        )
        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            assert isinstance(loop.strategy, MetacognitiveStrategy)

    def test_tick_with_metacognition_does_not_crash(self):
        engine = _make_engine(metacognition_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestLanguageIntegration:
    """Language engine wiring when language_enabled=True."""

    def test_language_engine_created(self):
        engine = _make_engine(language_enabled=True)
        assert engine.language_engine is not None

    def test_language_analyzer_created(self):
        engine = _make_engine(language_enabled=True)
        assert engine.language_analyzer is not None

    def test_agents_registered_with_language(self):
        engine = _make_engine(language_enabled=True)
        for agent in engine.agents:
            agent_id = str(agent.agent_id)
            assert agent_id in engine.language_engine._lexicons

    def test_tick_with_language_does_not_crash(self):
        engine = _make_engine(language_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestEffectivenessIntegration:
    """Effectiveness scoring wiring when effectiveness_scoring_enabled=True."""

    def test_effectiveness_engine_created(self):
        engine = _make_engine(effectiveness_scoring_enabled=True)
        assert engine.effectiveness_engine is not None

    def test_effectiveness_none_when_disabled(self):
        engine = _make_engine(effectiveness_scoring_enabled=False)
        assert engine.effectiveness_engine is None

    def test_tick_with_effectiveness_does_not_crash(self):
        engine = _make_engine(effectiveness_scoring_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestTheoryOfMindIntegration:
    """ToM wiring when theory_of_mind_enabled=True."""

    def test_strategies_wrapped_with_tom(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        from cogniarch.cognition.strategies.tom_strategy import TheoryOfMindStrategy
        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None
            assert isinstance(loop.strategy, TheoryOfMindStrategy)

    def test_tick_with_tom_does_not_crash(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        for _ in range(10):
            engine.step_all()
        assert engine.state.tick == 10


class TestMultipleSubsystems:
    """Multiple subsystems enabled simultaneously."""

    def test_all_optional_subsystems_enabled(self):
        """Smoke test: all optional features on at once."""
        engine = _make_engine(
            coalitions_enabled=True,
            evolution_enabled=True,
            cultural_transmission_enabled=True,
            metacognition_enabled=True,
            language_enabled=True,
            effectiveness_scoring_enabled=True,
            theory_of_mind_enabled=True,
            threshold_learning_enabled=True,
        )
        # Run 20 ticks — should not crash
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20
        assert engine.registry.count_living >= 0  # Some may have died

    def test_tom_plus_cultural_wrapping_order(self):
        """When both ToM and cultural are enabled, both wrappers apply."""
        engine = _make_engine(
            theory_of_mind_enabled=True,
            cultural_transmission_enabled=True,
        )
        from cogniarch.cognition.strategies.cultural_strategy import (
            CulturallyModulatedStrategy,
        )
        from cogniarch.cognition.strategies.tom_strategy import TheoryOfMindStrategy

        for agent in engine.agents:
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            strategy = loop.strategy
            # Outermost should be cultural (applied after ToM)
            assert isinstance(strategy, CulturallyModulatedStrategy)
            # Inner should be ToM
            assert isinstance(strategy._inner, TheoryOfMindStrategy)


class TestConflictResolution:
    """Simultaneous actions and conflict resolution."""

    def test_simultaneous_ticks_dont_crash(self):
        """Multiple agents acting on same tick resolves without error."""
        engine = _make_engine(num_agents=5, agent_archetypes=[
            "aggressor", "aggressor", "diplomat", "gatherer", "explorer",
        ])
        for _ in range(20):
            engine.step_all()
        # No crash = pass
        assert engine.state.tick == 20
