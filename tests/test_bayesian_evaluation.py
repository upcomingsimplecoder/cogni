"""Tests for BayesianEvaluation — Bayesian belief-tracking evaluation strategy."""

from __future__ import annotations

import pytest

from cogniarch.agents.archetypes import spawn_archetype
from cogniarch.awareness.bayesian_reflection import BayesianEvaluation
from cogniarch.awareness.types import AgentSummary, Reflection, Sensation, TileSummary
from cogniarch.cognition.beliefs import BeliefState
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
) -> Sensation:
    """Build a minimal Sensation for testing."""
    return Sensation(
        tick=tick,
        own_needs=own_needs or {"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
        own_position=own_position,
        own_inventory={},
        visible_tiles=visible_tiles or [],
        visible_agents=visible_agents or [],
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
    ev = BayesianEvaluation()
    sensation = make_sensation()
    result = ev.evaluate(agent, engine, sensation)
    assert isinstance(result, Reflection)


# ---------------------------------------------------------------------------
# Test 2: Creates BeliefState in registry on first call
# ---------------------------------------------------------------------------


def test_creates_belief_state_on_first_call(engine, agent):
    ev = BayesianEvaluation()
    # Before evaluate — nothing in registry
    assert engine.registry.get_cognitive_state(agent.agent_id, "bayesian") is None

    ev.evaluate(agent, engine, make_sensation())

    beliefs = engine.registry.get_cognitive_state(agent.agent_id, "bayesian")
    assert beliefs is not None
    assert isinstance(beliefs, BeliefState)


# ---------------------------------------------------------------------------
# Test 3: Reuses existing BeliefState (same object on 2nd call)
# ---------------------------------------------------------------------------


def test_reuses_existing_belief_state(engine, agent):
    ev = BayesianEvaluation()
    ev.evaluate(agent, engine, make_sensation(tick=0))
    beliefs_first = engine.registry.get_cognitive_state(agent.agent_id, "bayesian")

    ev.evaluate(agent, engine, make_sensation(tick=1))
    beliefs_second = engine.registry.get_cognitive_state(agent.agent_id, "bayesian")

    assert beliefs_first is beliefs_second


# ---------------------------------------------------------------------------
# Test 4: Observing an attack increases threat_level
# ---------------------------------------------------------------------------


def test_attack_increases_threat_level(engine, agent):
    ev = BayesianEvaluation()

    # Baseline with no visible agents
    baseline = ev.evaluate(agent, engine, make_sensation(tick=0))

    # Now an agent attacks us
    attacker = make_agent_summary(
        agent_id="attacker_42",
        last_action="attack",
        last_action_target=agent.agent_id,
    )
    sensation_with_attack = make_sensation(tick=1, visible_agents=[attacker])
    after_attack = ev.evaluate(agent, engine, sensation_with_attack)

    assert after_attack.threat_level > baseline.threat_level


# ---------------------------------------------------------------------------
# Test 5: belief_entropy is set on Reflection (not None, in [0, 1])
# ---------------------------------------------------------------------------


def test_belief_entropy_set_and_in_range(engine, agent):
    ev = BayesianEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())
    assert result.belief_entropy is not None
    assert 0.0 <= result.belief_entropy <= 1.0


# ---------------------------------------------------------------------------
# Test 6: threat_variance is set on Reflection (not None, >= 0)
# ---------------------------------------------------------------------------


def test_threat_variance_set_and_nonnegative(engine, agent):
    ev = BayesianEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())
    assert result.threat_variance is not None
    assert result.threat_variance >= 0.0


# ---------------------------------------------------------------------------
# Test 7: High entropy boosts explore_affordance (> 0.5 with empty sensation)
# ---------------------------------------------------------------------------


def test_high_entropy_boosts_explore_affordance(engine, agent):
    """Empty beliefs → entropy=1.0 → explore_affordance should be boosted above 0.5."""
    ev = BayesianEvaluation()
    result = ev.evaluate(agent, engine, make_sensation())

    # No beliefs → entropy = 1.0 → explore = base*0.5 + 1.0*0.5 ≥ 0.5
    assert result.explore_affordance > 0.5


# ---------------------------------------------------------------------------
# Test 8: Remembered hostile agent creates ambient threat
# (attack on tick 1, invisible on tick 10 → threat > 0.05)
# ---------------------------------------------------------------------------


def test_remembered_hostile_agent_creates_ambient_threat(engine, agent):
    ev = BayesianEvaluation()

    # Tick 1: agent attacks us, is visible
    attacker = make_agent_summary(
        agent_id="hostile_99",
        last_action="attack",
        last_action_target=agent.agent_id,
    )
    ev.evaluate(agent, engine, make_sensation(tick=1, visible_agents=[attacker]))

    # Tick 10: attacker is no longer visible — ambient threat should still be elevated
    result_invisible = ev.evaluate(
        agent, engine, make_sensation(tick=10, visible_agents=[])
    )

    # Threat must exceed the 0.05 floor (ambient threat from remembered hostile)
    assert result_invisible.threat_level > 0.05


# ---------------------------------------------------------------------------
# Test 9: Ambient threat decays
# (threat at tick 50 >= threat at tick 200 — staleness erodes ambient signal)
# ---------------------------------------------------------------------------


def test_ambient_threat_decays_over_time(engine, agent):
    """Create a second engine/agent pair so we get two clean starting states."""
    config = SimulationConfig(num_agents=0, max_ticks=300, world_width=16, world_height=16)

    # --- Setup A: measure threat at tick 50 ---
    engine_a = SimulationEngine(config)
    agent_a = spawn_archetype("survivalist", "agent_a", engine_a, x=8, y=8)
    ev_a = BayesianEvaluation()

    attacker_a = make_agent_summary(
        agent_id="hostile_mem",
        last_action="attack",
        last_action_target=agent_a.agent_id,
    )
    # Tick 1: observe the attack
    ev_a.evaluate(agent_a, engine_a, make_sensation(tick=1, visible_agents=[attacker_a]))
    # Tick 50: no longer visible
    result_50 = ev_a.evaluate(agent_a, engine_a, make_sensation(tick=50, visible_agents=[]))

    # --- Setup B: measure threat at tick 200 ---
    engine_b = SimulationEngine(config)
    agent_b = spawn_archetype("survivalist", "agent_b", engine_b, x=8, y=8)
    ev_b = BayesianEvaluation()

    attacker_b = make_agent_summary(
        agent_id="hostile_mem",
        last_action="attack",
        last_action_target=agent_b.agent_id,
    )
    # Tick 1: observe the attack
    ev_b.evaluate(agent_b, engine_b, make_sensation(tick=1, visible_agents=[attacker_b]))
    # Tick 200: staleness = 199 ticks — ambient factor = max(0, 1 - 199/100) = 0
    result_200 = ev_b.evaluate(
        agent_b, engine_b, make_sensation(tick=200, visible_agents=[])
    )

    assert result_50.threat_level >= result_200.threat_level
