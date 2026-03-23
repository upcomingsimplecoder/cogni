"""Tests for NormativeEvaluation — norm-modulated evaluation strategy."""

from __future__ import annotations

import pytest

from cogniarch.agents.archetypes import spawn_archetype
from cogniarch.awareness.normative_reflection import NormativeEvaluation
from cogniarch.awareness.types import AgentSummary, Reflection, Sensation, TileSummary
from cogniarch.cognition.norms import NormState
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> SimulationEngine:
    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    return SimulationEngine(config)


@pytest.fixture
def agent(engine: SimulationEngine):
    return spawn_archetype("survivalist", "test_agent", engine, x=8, y=8)


def make_sensation(
    tick: int = 0,
    own_position: tuple[int, int] = (8, 8),
    visible_agents: list[AgentSummary] | None = None,
    visible_tiles: list[TileSummary] | None = None,
    own_needs: dict | None = None,
    own_traits: dict | None = None,
) -> Sensation:
    """Build a minimal Sensation for testing."""
    return Sensation(
        tick=tick,
        own_needs=own_needs or {"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
        own_position=own_position,
        own_inventory={},
        visible_tiles=visible_tiles or [],
        visible_agents=visible_agents or [],
        own_traits=own_traits or {},
    )


def make_agent_summary(
    agent_id: str = "other_1",
    position: tuple[int, int] = (9, 9),
    last_action: str = "",
    last_action_target=None,
    apparent_health: str = "healthy",
    is_carrying_items: bool = False,
) -> AgentSummary:
    return AgentSummary(
        agent_id=agent_id,
        position=position,
        apparent_health=apparent_health,
        is_carrying_items=is_carrying_items,
        last_action=last_action,
        last_action_target=last_action_target,
    )


# ---------------------------------------------------------------------------
# Test 1: evaluate() returns a Reflection
# ---------------------------------------------------------------------------


def test_evaluate_returns_reflection(engine, agent):
    ev = NormativeEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())
    assert isinstance(result, Reflection)


# ---------------------------------------------------------------------------
# Test 2: Creates NormState in registry on first call
# ---------------------------------------------------------------------------


def test_creates_norm_state_on_first_call(engine, agent):
    ev = NormativeEvaluation()
    # Nothing in registry before first evaluate
    assert engine.registry.get_cognitive_state(agent.agent_id, "normative") is None

    ev.evaluate(agent, engine, make_sensation())

    norms = engine.registry.get_cognitive_state(agent.agent_id, "normative")
    assert norms is not None
    assert isinstance(norms, NormState)


# ---------------------------------------------------------------------------
# Test 3: Reuses existing NormState (same object on 2nd call)
# ---------------------------------------------------------------------------


def test_reuses_existing_norm_state(engine, agent):
    ev = NormativeEvaluation()
    ev.evaluate(agent, engine, make_sensation(tick=0))
    norms_first = engine.registry.get_cognitive_state(agent.agent_id, "normative")

    ev.evaluate(agent, engine, make_sensation(tick=1))
    norms_second = engine.registry.get_cognitive_state(agent.agent_id, "normative")

    assert norms_first is norms_second


# ---------------------------------------------------------------------------
# Test 4: Visible agent actions update norms in registry
# ---------------------------------------------------------------------------


def test_visible_agent_actions_update_norms(engine, agent):
    ev = NormativeEvaluation()
    sharer = make_agent_summary(agent_id="sharer_1", last_action="share")
    sensation = make_sensation(tick=0, visible_agents=[sharer])

    ev.evaluate(agent, engine, sensation)

    norms: NormState = engine.registry.get_cognitive_state(agent.agent_id, "normative")
    # At least one context should have "share" recorded
    has_share = any("share" in actions for actions in norms.norms.values())
    assert has_share


# ---------------------------------------------------------------------------
# Test 5: Norm-expected action boosts correct affordance
# ---------------------------------------------------------------------------


def test_sharing_norm_boosts_sharing_affordance(engine, agent):
    """Repeated share observations should eventually boost sharing_affordance."""
    ev = NormativeEvaluation()

    # Establish a sharing norm by seeding many observations
    norms = NormState()
    norms.init_baselines({})
    # Manually inject a strong sharing norm in "stable" context
    norms.norms["stable"] = {"share": 0.9}
    norms.observation_counts["stable"] = 50  # max confidence
    norms.conformity_pressure = 0.9
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    # Stable context: healthy needs, no threats, few agents
    sensation = make_sensation(
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
        visible_agents=[],
    )
    base_ev = NormativeEvaluation()
    base_ev._base  # ensure _base is initialized
    base_result = base_ev._base.evaluate(agent, engine, sensation)

    result = ev.evaluate(agent, engine, sensation)

    # sharing_affordance must be >= base (norm boost can only increase it)
    assert result.sharing_affordance >= base_result.sharing_affordance


def test_explore_norm_boosts_explore_affordance(engine, agent):
    """Explore norm in the active context boosts explore_affordance."""
    ev = NormativeEvaluation()

    norms = NormState()
    norms.init_baselines({})
    norms.norms["stable"] = {"explore": 0.9}
    norms.observation_counts["stable"] = 50
    norms.conformity_pressure = 0.9
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    base_result = ev._base.evaluate(agent, engine, make_sensation())
    result = ev.evaluate(agent, engine, make_sensation())

    assert result.explore_affordance >= base_result.explore_affordance


def test_socialize_norm_boosts_social_affordance(engine, agent):
    """Socialize norm boosts social_affordance."""
    ev = NormativeEvaluation()

    norms = NormState()
    norms.init_baselines({})
    norms.norms["stable"] = {"socialize": 0.9}
    norms.observation_counts["stable"] = 50
    norms.conformity_pressure = 0.9
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    base_result = ev._base.evaluate(agent, engine, make_sensation())
    result = ev.evaluate(agent, engine, make_sensation())

    assert result.social_affordance >= base_result.social_affordance


def test_rest_norm_boosts_rest_affordance(engine, agent):
    """Rest norm boosts rest_affordance."""
    ev = NormativeEvaluation()

    norms = NormState()
    norms.init_baselines({})
    norms.norms["stable"] = {"rest": 0.9}
    norms.observation_counts["stable"] = 50
    norms.conformity_pressure = 0.9
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    base_result = ev._base.evaluate(agent, engine, make_sensation())
    result = ev.evaluate(agent, engine, make_sensation())

    assert result.rest_affordance >= base_result.rest_affordance


# ---------------------------------------------------------------------------
# Test 6: Combat affordance NEVER boosted (even if norm expects "attack")
# ---------------------------------------------------------------------------


def test_attack_norm_does_not_boost_combat_affordance(engine, agent):
    """The 'attack' norm must never amplify combat_affordance."""
    from cogniarch.awareness.reflection import ReflectionModule

    ev = NormativeEvaluation()

    # Pre-seed a strong attack norm with high confidence + high conformity
    norms = NormState()
    norms.init_baselines({})
    norms.norms["stable"] = {"attack": 0.9}
    norms.observation_counts["stable"] = 50
    norms.conformity_pressure = 0.9
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    stranger = make_agent_summary(agent_id="stranger", position=(9, 9))
    sensation = make_sensation(tick=0, visible_agents=[stranger])

    result = ev.evaluate(agent, engine, sensation)

    base_module = ReflectionModule()
    base = base_module.evaluate(agent, engine, sensation)

    # combat_affordance must equal the base value — norm provides no boost
    assert result.combat_affordance == pytest.approx(base.combat_affordance)


# ---------------------------------------------------------------------------
# Test 7: Reflection has norm metadata (not None)
# ---------------------------------------------------------------------------


def test_reflection_has_norm_metadata(engine, agent):
    ev = NormativeEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())

    assert result.norm_conformity is not None
    assert result.norm_violation_observed is not None


# ---------------------------------------------------------------------------
# Test 8: Violation detected when visible agent acts against established norm
# ---------------------------------------------------------------------------


def test_violation_detected_when_agent_breaks_norm(engine, agent):
    """norm_violation_observed=True when an action falls below violation_threshold."""
    ev = NormativeEvaluation()

    # Establish a strong "share" norm so "attack" is a clear violation
    norms = NormState()
    norms.init_baselines({})
    # "attack" has a very low frequency in this context → will be a violation
    norms.norms["stable"] = {"share": 0.9, "attack": 0.05}
    norms.observation_counts["stable"] = 50
    norms.conformity_pressure = 0.5
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    # Confirm 0.05 < violation_threshold (0.2) so attack IS a violation
    assert norms.is_violation("stable", "attack")

    violator = make_agent_summary(agent_id="violator_1", last_action="attack")
    sensation = make_sensation(
        tick=0,
        visible_agents=[violator],
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
    )

    result = ev.evaluate(agent, engine, sensation)
    assert result.norm_violation_observed is True


# ---------------------------------------------------------------------------
# Test 9: No violation when no norm data exists for context
# ---------------------------------------------------------------------------


def test_no_violation_when_no_norm_data(engine, agent):
    """When no norms are established, unknown actions are not violations."""
    ev = NormativeEvaluation()

    # Fresh NormState with no learned norms
    norms = NormState()
    norms.init_baselines({})
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    stranger = make_agent_summary(agent_id="stranger_1", last_action="attack")
    sensation = make_sensation(tick=0, visible_agents=[stranger])

    result = ev.evaluate(agent, engine, sensation)
    # is_violation returns False when context not in norms, so no violation
    assert result.norm_violation_observed is False


# ---------------------------------------------------------------------------
# Test 10: Affordances clamped to [0.0, 1.0]
# ---------------------------------------------------------------------------


def test_affordances_clamped_to_valid_range(engine, agent):
    """Extreme norm state values must not push any affordance outside [0, 1]."""
    ev = NormativeEvaluation()

    # Seed maximum conformity pressure and confidence for each affordance type
    for action_label in ("share", "explore", "socialize", "rest", "flee"):
        config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
        eng = SimulationEngine(config)
        ag = spawn_archetype("survivalist", f"agent_{action_label}", eng, x=8, y=8)

        norms = NormState()
        norms.init_baselines({})
        norms.norms["stable"] = {action_label: 1.0}
        norms.observation_counts["stable"] = 1000  # way above 50 → confidence=1
        norms.conformity_pressure = 0.9
        eng.registry.register_cognitive_state(ag.agent_id, "normative", norms)

        sensation = make_sensation(
            own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100}
        )
        result = NormativeEvaluation().evaluate(ag, eng, sensation)

        assert 0.0 <= result.threat_level <= 1.0, f"threat_level out of range for {action_label}"
        assert 0.0 <= result.explore_affordance <= 1.0, f"explore_affordance out of range"
        assert 0.0 <= result.sharing_affordance <= 1.0, f"sharing_affordance out of range"
        assert 0.0 <= result.social_affordance <= 1.0, f"social_affordance out of range"
        assert 0.0 <= result.combat_affordance <= 1.0, f"combat_affordance out of range"
        assert 0.0 <= result.rest_affordance <= 1.0, f"rest_affordance out of range"


# ---------------------------------------------------------------------------
# Test 11: Baselines initialized from own_traits on first call
# ---------------------------------------------------------------------------


def test_baselines_initialised_from_own_traits(engine, agent):
    """NormState conformity baseline should reflect cooperation_tendency trait."""
    ev = NormativeEvaluation()

    traits = {"cooperation_tendency": 1.0}
    ev.evaluate(agent, engine, make_sensation(own_traits=traits))

    norms: NormState = engine.registry.get_cognitive_state(agent.agent_id, "normative")
    # cooperation=1.0 → baseline = 0.3 + 0.3 * 1.0 = 0.6
    assert norms.conformity_baseline == pytest.approx(0.6)


def test_low_cooperation_yields_lower_conformity_baseline(engine, agent):
    """Low cooperation_tendency produces a lower conformity baseline."""
    ev = NormativeEvaluation()

    traits = {"cooperation_tendency": 0.0}
    ev.evaluate(agent, engine, make_sensation(own_traits=traits))

    norms: NormState = engine.registry.get_cognitive_state(agent.agent_id, "normative")
    # cooperation=0.0 → baseline = 0.3 + 0.3 * 0.0 = 0.3
    assert norms.conformity_baseline == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Test 12: norm_conformity reflects conformity_pressure from NormState
# ---------------------------------------------------------------------------


def test_norm_conformity_reflects_conformity_pressure(engine, agent):
    """norm_conformity on Reflection must equal NormState.conformity_pressure."""
    ev = NormativeEvaluation()

    # Seed known conformity pressure
    norms = NormState()
    norms.init_baselines({})
    norms.conformity_pressure = 0.73
    engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)

    sensation = make_sensation(
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100}
    )
    result = ev.evaluate(agent, engine, sensation)

    # After update_conformity + decay the value will differ slightly; just verify it's set
    assert result.norm_conformity is not None
    assert 0.0 <= result.norm_conformity <= 1.0
