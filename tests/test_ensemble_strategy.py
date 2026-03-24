"""Tests for EnsembleStrategy and ensemble architecture registration."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cogniarch.awareness.types import Intention, Reflection, Sensation
from cogniarch.cognition.strategies.arbitration import (
    ConfidenceArbitrator,
    ContextualArbitrator,
    MajorityArbitrator,
    WeightedIntention,
)
from cogniarch.cognition.strategies.ensemble_strategy import EnsembleStrategy, SubModule
from cogniarch.cognition.strategies.personality import PersonalityStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockEvaluation:
    """Minimal evaluation: returns a neutral reflection."""

    def evaluate(self, agent, engine, sensation: Sensation) -> Reflection:
        return Reflection(last_action_succeeded=True, need_trends={})


class MockStrategy:
    """Minimal strategy: always returns a fixed intention."""

    def __init__(self, goal: str = "explore", confidence: float = 0.5) -> None:
        self.goal = goal
        self.confidence = confidence

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        return Intention(
            primary_goal=self.goal,
            planned_actions=[self.goal],
            confidence=self.confidence,
        )


def _make_sensation(visible_agents: list | None = None) -> Sensation:
    return Sensation(
        tick=0,
        own_needs={"hunger": 50, "thirst": 50, "energy": 70, "health": 80},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=visible_agents or [],
    )


def _make_reflection(threat_level: float = 0.0, opportunity_score: float = 0.0) -> Reflection:
    return Reflection(
        last_action_succeeded=True,
        need_trends={},
        threat_level=threat_level,
        opportunity_score=opportunity_score,
    )


def _make_sub_module(name: str, goal: str = "explore", confidence: float = 0.5) -> SubModule:
    return SubModule(
        name=name,
        evaluation=MockEvaluation(),
        strategy=MockStrategy(goal=goal, confidence=confidence),
    )


# ---------------------------------------------------------------------------
# 1. Inheritance
# ---------------------------------------------------------------------------


def test_ensemble_strategy_is_personality_strategy():
    strategy = EnsembleStrategy()
    assert isinstance(strategy, PersonalityStrategy)


# ---------------------------------------------------------------------------
# 2. Empty sub-modules — falls back to PersonalityStrategy
# ---------------------------------------------------------------------------


def test_empty_sub_modules_falls_back_to_personality():
    strategy = EnsembleStrategy(sub_modules=[])
    sensation = _make_sensation()
    reflection = _make_reflection()
    # PersonalityStrategy will produce some intention (explore/wait/rest)
    intention = strategy.form_intention(sensation, reflection)
    assert isinstance(intention, Intention)
    assert intention.primary_goal in {"explore", "rest", "wait"}


# ---------------------------------------------------------------------------
# 3. Single sub-module — returns its intention directly
# ---------------------------------------------------------------------------


def test_single_sub_module_returns_its_intention():
    sub = _make_sub_module("alpha", goal="gather", confidence=0.8)
    strategy = EnsembleStrategy(sub_modules=[sub])

    intention = strategy.form_intention(_make_sensation(), _make_reflection())
    assert intention.primary_goal == "gather"
    assert intention.confidence == 0.8


# ---------------------------------------------------------------------------
# 4. Three sub-modules — arbitrator picks winner
# ---------------------------------------------------------------------------


def test_three_sub_modules_arbitrator_resolves():
    # Two vote "explore", one votes "flee" — majority wins
    subs = [
        _make_sub_module("a", goal="explore", confidence=0.6),
        _make_sub_module("b", goal="explore", confidence=0.7),
        _make_sub_module("c", goal="flee", confidence=0.99),
    ]
    strategy = EnsembleStrategy(sub_modules=subs, arbitrator=MajorityArbitrator())
    intention = strategy.form_intention(_make_sensation(), _make_reflection())
    assert intention.primary_goal == "explore"


# ---------------------------------------------------------------------------
# 5. Weights are passed through to WeightedIntention (via ConfidenceArbitrator)
# ---------------------------------------------------------------------------


def test_weights_influence_arbitration():
    # "flee" sub-module has low confidence but high weight → wins via ConfidenceArbitrator
    subs = [
        _make_sub_module("explore_mod", goal="explore", confidence=0.9),
        _make_sub_module("flee_mod", goal="flee", confidence=0.2),
    ]
    weights = [1.0, 10.0]  # flee_mod weight=10 → 10×0.2=2.0 beats 1×0.9=0.9
    strategy = EnsembleStrategy(
        sub_modules=subs,
        arbitrator=ConfidenceArbitrator(),
        weights=weights,
    )
    intention = strategy.form_intention(_make_sensation(), _make_reflection())
    assert intention.primary_goal == "flee"


def test_default_weights_are_uniform():
    subs = [_make_sub_module("a"), _make_sub_module("b"), _make_sub_module("c")]
    strategy = EnsembleStrategy(sub_modules=subs)
    assert strategy.weights == [1.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# 6. set_context stores agent and engine refs
# ---------------------------------------------------------------------------


def test_set_context_stores_refs():
    strategy = EnsembleStrategy()
    mock_agent = MagicMock()
    mock_engine = MagicMock()

    assert strategy._agent is None
    assert strategy._engine is None

    strategy.set_context(mock_agent, mock_engine)

    assert strategy._agent is mock_agent
    assert strategy._engine is mock_engine


# ---------------------------------------------------------------------------
# 7. Sub-evaluations called with agent and engine from context
# ---------------------------------------------------------------------------


def test_sub_evaluations_called_with_context():
    """Each sub-module's evaluate() receives the agent/engine from set_context."""
    mock_agent = MagicMock()
    mock_engine = MagicMock()

    call_log: list[tuple] = []

    class TrackingEvaluation:
        def evaluate(self, agent, engine, sensation):
            call_log.append((agent, engine))
            return Reflection(last_action_succeeded=True, need_trends={})

    subs = [
        SubModule("a", TrackingEvaluation(), MockStrategy()),
        SubModule("b", TrackingEvaluation(), MockStrategy()),
    ]
    strategy = EnsembleStrategy(sub_modules=subs)
    strategy.set_context(mock_agent, mock_engine)

    strategy.form_intention(_make_sensation(), _make_reflection())

    assert len(call_log) == 2
    for agent_arg, engine_arg in call_log:
        assert agent_arg is mock_agent
        assert engine_arg is mock_engine


# ---------------------------------------------------------------------------
# 8. Fallback to shared reflection when context not set
# ---------------------------------------------------------------------------


def test_fallback_to_shared_reflection_without_context():
    """If set_context was never called, sub-modules use the shared reflection."""
    received_reflections: list[Reflection] = []

    class TrackingStrategy:
        def form_intention(self, sensation, reflection):
            received_reflections.append(reflection)
            return Intention(primary_goal="explore", planned_actions=["explore"], confidence=0.5)

    sub = SubModule("a", MockEvaluation(), TrackingStrategy())
    strategy = EnsembleStrategy(sub_modules=[sub])
    # NOTE: set_context NOT called — _agent/_engine remain None

    shared_reflection = _make_reflection(threat_level=0.3)
    strategy.form_intention(_make_sensation(), shared_reflection)

    assert len(received_reflections) == 1
    assert received_reflections[0] is shared_reflection


# ---------------------------------------------------------------------------
# 9–10. Architecture registry contains both ensemble entries
# ---------------------------------------------------------------------------


def test_ensemble_cognitive_in_registry():
    from cogniarch.awareness.architecture import get_architectures
    archs = get_architectures()
    assert "ensemble_cognitive" in archs


def test_ensemble_balanced_in_registry():
    from cogniarch.awareness.architecture import get_architectures
    archs = get_architectures()
    assert "ensemble_balanced" in archs


def test_ensemble_cognitive_architecture_has_expected_components():
    from cogniarch.awareness.architecture import get_architectures
    arch = get_architectures()["ensemble_cognitive"]
    assert arch.name == "ensemble_cognitive"
    assert arch.perception is not None
    assert arch.evaluation is not None
    assert arch.deliberation is None


def test_ensemble_balanced_architecture_has_expected_components():
    from cogniarch.awareness.architecture import get_architectures
    arch = get_architectures()["ensemble_balanced"]
    assert arch.name == "ensemble_balanced"
    assert arch.perception is not None
    assert arch.evaluation is not None
    assert arch.deliberation is None


# ---------------------------------------------------------------------------
# 11. build_awareness_loop works for both ensemble architectures
# ---------------------------------------------------------------------------


def test_build_awareness_loop_ensemble_cognitive():
    from cogniarch.agents.archetypes import spawn_archetype
    from cogniarch.awareness.architecture import build_awareness_loop
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine = SimulationEngine(config)
    agent = spawn_archetype("survivalist", "test_ens_cog", engine, x=5, y=5)
    loop = build_awareness_loop(agent, "ensemble_cognitive")
    assert loop is not None
    assert isinstance(loop.strategy, EnsembleStrategy)


def test_build_awareness_loop_ensemble_balanced():
    from cogniarch.agents.archetypes import spawn_archetype
    from cogniarch.awareness.architecture import build_awareness_loop
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine = SimulationEngine(config)
    agent = spawn_archetype("survivalist", "test_ens_bal", engine, x=5, y=5)
    loop = build_awareness_loop(agent, "ensemble_balanced")
    assert loop is not None
    assert isinstance(loop.strategy, EnsembleStrategy)


# ---------------------------------------------------------------------------
# 12. End-to-end: tick() delivers set_context and produces an expression
# ---------------------------------------------------------------------------


def test_ensemble_tick_produces_expression():
    """Verifies the full loop.tick() path: set_context called, intention formed, expression returned."""
    from cogniarch.agents.archetypes import spawn_archetype
    from cogniarch.awareness.architecture import build_awareness_loop
    from cogniarch.awareness.types import Expression
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(
        num_agents=0, max_ticks=10, world_width=16, world_height=16, seed=42
    )
    engine = SimulationEngine(config)
    agent = spawn_archetype("survivalist", "tick_test", engine, x=5, y=5)
    loop = build_awareness_loop(agent, "ensemble_balanced")

    expression = loop.tick(engine)

    assert isinstance(expression, Expression)
    # Context should now be set after tick
    assert loop.strategy._agent is agent
    assert loop.strategy._engine is engine


def test_ensemble_cognitive_tick_produces_expression():
    from cogniarch.agents.archetypes import spawn_archetype
    from cogniarch.awareness.architecture import build_awareness_loop
    from cogniarch.awareness.types import Expression
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(
        num_agents=0, max_ticks=10, world_width=16, world_height=16, seed=42
    )
    engine = SimulationEngine(config)
    agent = spawn_archetype("survivalist", "tick_cog_test", engine, x=5, y=5)
    loop = build_awareness_loop(agent, "ensemble_cognitive")

    expression = loop.tick(engine)

    assert isinstance(expression, Expression)
    assert loop.strategy._agent is agent
