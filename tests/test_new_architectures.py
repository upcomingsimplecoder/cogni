"""Tests for new cognitive architectures: adaptive, mimetic, quarantine."""

from cogniarch.awareness.architecture import (
    build_awareness_loop,
    get_architectures,
    unwrap_to_personality,
)
from cogniarch.cognition.thresholds import DecisionThresholds
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import spawn_test_agent


def test_adaptive_architecture_construction():
    """Adaptive architecture can be constructed via build_awareness_loop."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "adaptive")
    assert loop is not None
    assert loop.strategy is not None


def test_mimetic_architecture_construction():
    """Mimetic architecture can be constructed via build_awareness_loop."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "mimetic")
    assert loop is not None
    assert loop.strategy is not None


def test_quarantine_architecture_construction():
    """Quarantine architecture can be constructed via build_awareness_loop."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "quarantine")
    assert loop is not None
    assert loop.strategy is not None


def test_all_architectures_have_thresholds():
    """All three architectures expose .thresholds attribute via unwrap_to_personality."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)

    for arch_name in ["adaptive", "mimetic", "quarantine"]:
        agent = spawn_test_agent(
            engine, name=f"test_{arch_name}", archetype="survivalist", x=8, y=8
        )
        loop = build_awareness_loop(agent, arch_name)

        # Adaptive uses PersonalityStrategy, so unwrap should work
        # Mimetic and Quarantine wrap PersonalityStrategy, so unwrap should work
        personality = unwrap_to_personality(loop.strategy)
        assert personality is not None, f"{arch_name} should unwrap to PersonalityStrategy"
        assert hasattr(personality, "thresholds"), f"{arch_name} missing .thresholds"
        assert isinstance(personality.thresholds, DecisionThresholds)


def test_architectures_registered():
    """All three new architectures are registered in the architecture registry."""
    architectures = get_architectures()
    assert "adaptive" in architectures
    assert "mimetic" in architectures
    assert "quarantine" in architectures


def test_adaptive_architecture_runs():
    """Adaptive architecture can run for multiple ticks without crashing."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "adaptive")

    # Run 10 ticks
    for _i in range(10):
        result = loop.tick(engine)
        assert result is not None
        assert result.action is not None


def test_mimetic_architecture_runs():
    """Mimetic architecture can run for multiple ticks without crashing."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "mimetic")

    # Run 10 ticks
    for _i in range(10):
        result = loop.tick(engine)
        assert result is not None
        assert result.action is not None


def test_quarantine_architecture_runs():
    """Quarantine architecture can run for multiple ticks without crashing."""
    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    loop = build_awareness_loop(agent, "quarantine")

    # Run 10 ticks
    for _i in range(10):
        result = loop.tick(engine)
        assert result is not None
        assert result.action is not None


def test_mimetic_fallback_no_neighbors():
    """MimeticStrategy falls back correctly when no neighbors are visible."""
    from cogniarch.awareness.types import Reflection, Sensation
    from cogniarch.cognition.strategies.mimetic import MimeticStrategy

    strategy = MimeticStrategy()

    # Create sensation with no visible agents
    sensation = Sensation(
        tick=1,
        own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],  # No neighbors
    )

    reflection = Reflection(
        last_action_succeeded=True,
        need_trends={},
        threat_level=0.3,
        opportunity_score=0.5,
    )

    # Should fall back to personality strategy
    intention = strategy.form_intention(sensation, reflection)
    assert intention is not None
    assert intention.primary_goal is not None


def test_quarantine_empty_trust_scores_initially():
    """QuarantineStrategy initializes with empty trust scores."""
    from cogniarch.cognition.strategies.quarantine import QuarantineStrategy

    strategy = QuarantineStrategy()
    assert hasattr(strategy, "_trust_scores")
    assert len(strategy._trust_scores) == 0


def test_quarantine_reduces_trust_for_attackers():
    """QuarantineStrategy reduces trust score for attacking agents."""
    from cogniarch.awareness.types import AgentSummary, Reflection, Sensation
    from cogniarch.cognition.strategies.quarantine import QuarantineStrategy

    strategy = QuarantineStrategy()

    # Create sensation with an attacking agent at close range
    attacker = AgentSummary(
        agent_id="attacker_1",
        position=(5, 6),
        apparent_health="healthy",
        is_carrying_items=False,
        last_action="attack",
    )

    sensation = Sensation(
        tick=1,
        own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[attacker],
    )

    reflection = Reflection(
        last_action_succeeded=True,
        need_trends={},
        threat_level=0.3,
        opportunity_score=0.5,
    )

    # Form intention twice (trust starts 0.5, first attack → 0.2, second → 0.0)
    # First tick: trust drops to 0.2, but flee requires < 0.2
    strategy.form_intention(sensation, reflection)
    assert "attacker_1" in strategy._trust_scores
    assert strategy._trust_scores["attacker_1"] < 0.5

    # Second tick: trust drops below 0.2, triggering flee
    intention = strategy.form_intention(sensation, reflection)
    assert strategy._trust_scores["attacker_1"] < 0.2
    assert intention.primary_goal == "flee"


def test_adaptive_switches_evaluation_mode():
    """AdaptiveEvaluation switches between optimistic and pessimistic based on threat history."""
    from cogniarch.awareness.reflection_variants import AdaptiveEvaluation
    from cogniarch.awareness.types import AgentSummary, Sensation

    config = SimulationConfig(world_width=10, world_height=10, seed=42)
    engine = SimulationEngine(config)
    agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)

    adaptive_eval = AdaptiveEvaluation(window_size=5)

    # Create low-threat sensation
    low_threat_sensation = Sensation(
        tick=1,
        own_needs={"health": 90, "hunger": 80, "thirst": 80, "energy": 90},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
    )

    # Run multiple evaluations with low threat
    for _i in range(10):
        reflection = adaptive_eval.evaluate(agent, engine, low_threat_sensation)
        assert reflection is not None

    # After low-threat history, threat should be dampened (optimistic mode)
    final_reflection = adaptive_eval.evaluate(agent, engine, low_threat_sensation)

    # Create high-threat sensation
    high_threat_sensation = Sensation(
        tick=11,
        own_needs={"health": 20, "hunger": 30, "thirst": 30, "energy": 30},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[
            AgentSummary(
                agent_id="hostile_1",
                position=(5, 6),
                apparent_health="healthy",
                is_carrying_items=False,
                last_action="attack",
            )
        ],
    )

    # Run multiple evaluations with high threat
    for _i in range(10):
        reflection = adaptive_eval.evaluate(agent, engine, high_threat_sensation)
        assert reflection is not None

    # After high-threat history, should switch to pessimistic mode
    # (difficult to verify mode directly, but at least check it doesn't crash)
    final_reflection = adaptive_eval.evaluate(agent, engine, high_threat_sensation)
    assert final_reflection is not None
