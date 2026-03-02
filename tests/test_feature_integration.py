"""Integration tests verifying disabled-by-default features work when enabled.

These tests ensure that each optional subsystem (Theory of Mind, Evolution,
Coalitions, Metacognition, Language) actually activates and doesn't crash
when its feature flag is turned on.
"""

from __future__ import annotations

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def _make_engine(**kwargs) -> SimulationEngine:
    """Create engine with specified feature flags and run setup."""
    defaults = dict(
        world_width=16, world_height=16, seed=42,
        max_ticks=30, num_agents=4,
        agent_archetypes=["gatherer", "explorer", "diplomat", "survivalist"],
    )
    defaults.update(kwargs)
    engine = SimulationEngine(SimulationConfig(**defaults))
    engine.setup_multi_agent()
    return engine


class TestTheoryOfMindIntegration:
    """Verify ToM subsystem activates when enabled."""

    def test_tom_enabled_no_crash(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_tom_agents_have_awareness_loops(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None, f"Agent {agent.agent_id} missing awareness loop"


class TestEvolutionIntegration:
    """Verify evolution subsystem activates when enabled."""

    def test_evolution_enabled_no_crash(self):
        engine = _make_engine(evolution_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_population_manager_created(self):
        engine = _make_engine(evolution_enabled=True)
        assert hasattr(engine, "population_manager") or hasattr(engine, "evolution_manager")


class TestCoalitionsIntegration:
    """Verify coalition subsystem activates when enabled."""

    def test_coalitions_enabled_no_crash(self):
        engine = _make_engine(coalitions_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_coalition_manager_exists(self):
        engine = _make_engine(coalitions_enabled=True)
        assert engine.coalition_manager is not None


class TestMetacognitionIntegration:
    """Verify metacognition subsystem activates when enabled."""

    def test_metacognition_enabled_no_crash(self):
        engine = _make_engine(metacognition_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_metacognition_engine_exists(self):
        engine = _make_engine(metacognition_enabled=True)
        assert hasattr(engine, "metacognition_engine") and engine.metacognition_engine is not None


class TestLanguageIntegration:
    """Verify language subsystem activates when enabled."""

    def test_language_enabled_no_crash(self):
        engine = _make_engine(language_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_language_engine_exists(self):
        engine = _make_engine(language_enabled=True)
        assert hasattr(engine, "language_engine") and engine.language_engine is not None


class TestAllFeaturesSmoke:
    """Smoke test: all features enabled simultaneously."""

    def test_all_features_no_crash(self, engine_all_features):
        for _ in range(30):
            engine_all_features.step_all()
        assert engine_all_features.state.tick == 30
        assert engine_all_features.registry.count_living > 0


class TestThresholdLearningCoupling:
    """Verify threshold learning auto-enables effectiveness scoring."""

    def test_coupling_auto_enables(self):
        config = SimulationConfig(threshold_learning_enabled=True)
        assert config.effectiveness_scoring_enabled is True

    def test_coupling_not_needed_when_both_set(self):
        config = SimulationConfig(
            threshold_learning_enabled=True,
            effectiveness_scoring_enabled=True,
        )
        assert config.effectiveness_scoring_enabled is True
