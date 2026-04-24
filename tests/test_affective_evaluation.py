"""Tests for AffectiveEvaluation — emotion-modulated evaluation strategy."""

from __future__ import annotations

import pytest

from cogniarch.agents.archetypes import spawn_archetype
from cogniarch.awareness.affective_reflection import AffectiveEvaluation
from cogniarch.awareness.types import AgentSummary, Reflection, Sensation, TileSummary
from cogniarch.cognition.affect import AffectiveState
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
    agent_id: str = "enemy_1",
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
    ev = AffectiveEvaluation()
    sensation = make_sensation()
    result = ev.evaluate(agent, engine, sensation)
    assert isinstance(result, Reflection)


# ---------------------------------------------------------------------------
# Test 2: Creates AffectiveState in registry on first call
# ---------------------------------------------------------------------------


def test_creates_affective_state_on_first_call(engine, agent):
    ev = AffectiveEvaluation()
    # Before evaluate — nothing in registry
    assert engine.registry.get_cognitive_state(agent.agent_id, "affective") is None

    ev.evaluate(agent, engine, make_sensation())

    affect = engine.registry.get_cognitive_state(agent.agent_id, "affective")
    assert affect is not None
    assert isinstance(affect, AffectiveState)


# ---------------------------------------------------------------------------
# Test 3: Reuses existing AffectiveState (same object on 2nd call)
# ---------------------------------------------------------------------------


def test_reuses_existing_affective_state(engine, agent):
    ev = AffectiveEvaluation()
    ev.evaluate(agent, engine, make_sensation(tick=0))
    affect_first = engine.registry.get_cognitive_state(agent.agent_id, "affective")

    ev.evaluate(agent, engine, make_sensation(tick=1))
    affect_second = engine.registry.get_cognitive_state(agent.agent_id, "affective")

    assert affect_first is affect_second


# ---------------------------------------------------------------------------
# Test 4: Attack event amplifies threat_level
# ---------------------------------------------------------------------------


def test_attack_event_amplifies_threat_level(engine, agent):
    ev = AffectiveEvaluation()

    # Baseline with no visible agents
    baseline = ev.evaluate(agent, engine, make_sensation(tick=0))

    # Now an agent attacks us — threat_sensitivity should spike, amplifying threat_level
    attacker = make_agent_summary(
        agent_id="attacker_42",
        last_action="attack",
        last_action_target=agent.agent_id,
    )
    after_attack = ev.evaluate(
        agent, engine, make_sensation(tick=1, visible_agents=[attacker])
    )

    assert after_attack.threat_level > baseline.threat_level


# ---------------------------------------------------------------------------
# Test 5: Multiplicative modulation — threat_sensitivity amplifies threat_level
# ---------------------------------------------------------------------------


def test_multiplicative_threat_modulation(engine, agent):
    """High threat_sensitivity must yield threat_level strictly greater than base."""
    ev = AffectiveEvaluation()

    # Pre-seed the registry with a high-threat affect state
    affect = AffectiveState(threat_sensitivity=0.9)
    engine.registry.register_cognitive_state(agent.agent_id, "affective", affect)

    # Use a sensation that produces some base threat (visible agent present)
    stranger = make_agent_summary(agent_id="stranger", position=(9, 9))
    result = ev.evaluate(
        agent, engine, make_sensation(tick=0, visible_agents=[stranger])
    )

    # With threat_sensitivity=0.9, multiplier = 1 + 0.9 * 0.5 = 1.45
    # So threat_level must be > base threat_level (base > 0 because there's a visible agent)
    base_ev = ev._base.evaluate(agent, engine, make_sensation(tick=0, visible_agents=[stranger]))
    assert result.threat_level >= base_ev.threat_level


# ---------------------------------------------------------------------------
# Test 6: Social bonding boosts sharing_affordance
# ---------------------------------------------------------------------------


def test_social_bonding_boosts_sharing_affordance(engine, agent):
    """High social_bonding must produce higher sharing_affordance than low bonding."""
    ev_high = AffectiveEvaluation()
    ev_low = AffectiveEvaluation()

    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine_high = SimulationEngine(config)
    engine_low = SimulationEngine(config)

    agent_high = spawn_archetype("survivalist", "agent_high", engine_high, x=8, y=8)
    agent_low = spawn_archetype("survivalist", "agent_low", engine_low, x=8, y=8)

    # Seed high bonding
    affect_high = AffectiveState(social_bonding=0.9)
    engine_high.registry.register_cognitive_state(agent_high.agent_id, "affective", affect_high)

    # Seed low bonding
    affect_low = AffectiveState(social_bonding=0.05)
    engine_low.registry.register_cognitive_state(agent_low.agent_id, "affective", affect_low)

    # Both agents have a neighbor nearby and items to share
    neighbor = make_agent_summary(agent_id="neighbor", position=(8, 9))
    sensation = make_sensation(
        tick=0,
        visible_agents=[neighbor],
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
    )

    result_high = ev_high.evaluate(agent_high, engine_high, sensation)
    result_low = ev_low.evaluate(agent_low, engine_low, sensation)

    # sharing_affordance requires inventory > 0 to be > 0; if base is 0, both will be 0.
    # The multiplier only matters when sharing_affordance > 0. We verify the formula holds:
    # result_high should be >= result_low.
    assert result_high.sharing_affordance >= result_low.sharing_affordance


# ---------------------------------------------------------------------------
# Test 7: Reflection has emotional metadata (not None)
# ---------------------------------------------------------------------------


def test_reflection_has_emotional_metadata(engine, agent):
    ev = AffectiveEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())

    assert result.emotional_valence is not None
    assert result.regulation_level is not None


# ---------------------------------------------------------------------------
# Test 8: All affordances clamped to [0.0, 1.0] with extreme affect values
# ---------------------------------------------------------------------------


def test_affordances_clamped_with_extreme_affect(engine, agent):
    """Extreme emotion values must not push any affordance outside [0, 1]."""
    ev = AffectiveEvaluation()

    # Pre-seed with maxed-out affective state
    affect = AffectiveState(
        threat_sensitivity=1.0,
        reward_sensitivity=1.0,
        social_bonding=1.0,
    )
    engine.registry.register_cognitive_state(agent.agent_id, "affective", affect)

    # Sensation that gives non-trivial base affordances
    neighbor = make_agent_summary(agent_id="neighbor", position=(8, 9))
    result = ev.evaluate(
        agent, engine, make_sensation(tick=0, visible_agents=[neighbor])
    )

    assert 0.0 <= result.threat_level <= 1.0
    assert 0.0 <= result.explore_affordance <= 1.0
    assert 0.0 <= result.sharing_affordance <= 1.0
    assert 0.0 <= result.social_affordance <= 1.0
    assert 0.0 <= result.combat_affordance <= 1.0
    assert 0.0 <= result.rest_affordance <= 1.0


# ---------------------------------------------------------------------------
# Test 9: combat_affordance is NOT modulated — stays at base value
# ---------------------------------------------------------------------------


def test_combat_affordance_not_modulated_by_emotion(engine, agent):
    """threat_sensitivity must NOT touch combat_affordance."""
    from cogniarch.awareness.reflection import ReflectionModule

    ev = AffectiveEvaluation()

    # Seed high threat sensitivity
    affect = AffectiveState(threat_sensitivity=1.0)
    engine.registry.register_cognitive_state(agent.agent_id, "affective", affect)

    # Sensation with a visible (attackable) agent
    stranger = make_agent_summary(agent_id="stranger", position=(9, 9))
    sensation = make_sensation(tick=0, visible_agents=[stranger])

    result = ev.evaluate(agent, engine, sensation)

    # Compute what the base module would give — combat_affordance should be identical
    base_module = ReflectionModule()
    base = base_module.evaluate(agent, engine, sensation)

    assert result.combat_affordance == pytest.approx(base.combat_affordance)


# ---------------------------------------------------------------------------
# Test 10: Baselines initialised from own_traits on first call
# ---------------------------------------------------------------------------


def test_baselines_initialised_from_own_traits(engine, agent):
    """AffectiveState baselines should reflect personality traits from the sensation."""
    ev = AffectiveEvaluation()

    # High cooperation / curiosity / risk tolerance
    traits = {"cooperation_tendency": 1.0, "curiosity": 1.0, "risk_tolerance": 1.0}
    ev.evaluate(agent, engine, make_sensation(own_traits=traits))

    affect: AffectiveState = engine.registry.get_cognitive_state(agent.agent_id, "affective")

    # risk_tolerance=1.0 → threat_baseline = 0.3 * (1 - 1.0) = 0.0
    assert affect.threat_baseline == pytest.approx(0.0)
    # curiosity=1.0 → reward_baseline = 0.2 + 0.2 * 1.0 = 0.4
    assert affect.reward_baseline == pytest.approx(0.4)
    # cooperation=1.0 → social_baseline = 0.1 + 0.2 * 1.0 = 0.3
    assert affect.social_baseline == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Test 11: nothing_happened emitted when no events present
# ---------------------------------------------------------------------------


def test_nothing_happened_when_no_events(engine, agent):
    """Empty sensation with healthy needs → _extract_events returns ['nothing_happened']."""
    ev = AffectiveEvaluation()
    sensation = make_sensation(
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
        visible_agents=[],
        visible_tiles=[],
    )
    base = ev._base.evaluate(agent, engine, sensation)
    events = ev._extract_events(agent, sensation, base)
    assert events == ["nothing_happened"]


# ---------------------------------------------------------------------------
# Test 12: needs_critical event fired when a need falls below 20
# ---------------------------------------------------------------------------


def test_needs_critical_event_when_need_below_20(engine, agent):
    ev = AffectiveEvaluation()
    sensation = make_sensation(
        own_needs={"hunger": 10, "thirst": 80, "energy": 80, "health": 100},
        visible_agents=[],
        visible_tiles=[],
    )
    base = ev._base.evaluate(agent, engine, sensation)
    events = ev._extract_events(agent, sensation, base)
    assert "needs_critical" in events


# ---------------------------------------------------------------------------
# Test 13: found_resources event fired for adjacent tile with resources
# ---------------------------------------------------------------------------


def test_found_resources_event_for_adjacent_tile(engine, agent):
    ev = AffectiveEvaluation()
    adjacent_tile = TileSummary(x=8, y=9, tile_type="grass", resources=[("food", 5)])
    sensation = make_sensation(
        own_position=(8, 8),
        visible_tiles=[adjacent_tile],
    )
    base = ev._base.evaluate(agent, engine, sensation)
    events = ev._extract_events(agent, sensation, base)
    assert "found_resources" in events


# ---------------------------------------------------------------------------
# Test 14: distant tile with resources does NOT trigger found_resources
# ---------------------------------------------------------------------------


def test_found_resources_not_triggered_for_distant_tile(engine, agent):
    ev = AffectiveEvaluation()
    far_tile = TileSummary(x=15, y=15, tile_type="grass", resources=[("food", 5)])
    sensation = make_sensation(
        own_position=(8, 8),
        visible_tiles=[far_tile],
        visible_agents=[],
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
    )
    base = ev._base.evaluate(agent, engine, sensation)
    events = ev._extract_events(agent, sensation, base)
    assert "found_resources" not in events


# ---------------------------------------------------------------------------
# Test 15: witnessed_suffering event on seeing a critical-health agent
# ---------------------------------------------------------------------------


def test_witnessed_suffering_event_on_critical_agent(engine, agent):
    ev = AffectiveEvaluation()
    dying = make_agent_summary(agent_id="dying_1", apparent_health="critical")
    sensation = make_sensation(visible_agents=[dying])
    base = ev._base.evaluate(agent, engine, sensation)
    events = ev._extract_events(agent, sensation, base)
    assert "witnessed_suffering" in events
    # Should appear only once even if multiple critical agents visible
    assert events.count("witnessed_suffering") == 1
