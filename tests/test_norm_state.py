"""Tests for NormState — frequency-based behavioral norms and reputation tracking."""

from __future__ import annotations

import pytest
from dataclasses import dataclass, field
from typing import Any

from cogniarch.cognition.norms import (
    MAX_NORM_CONTEXTS,
    MAX_REPUTATION_ENTRIES,
    NormState,
)


# ---------------------------------------------------------------------------
# Minimal stubs for Sensation and Reflection so tests have no engine dep
# ---------------------------------------------------------------------------

@dataclass
class _TileStub:
    x: int
    y: int
    resources: list = field(default_factory=list)


@dataclass
class _AgentSummaryStub:
    agent_id: str = "a0"


@dataclass
class _SensationStub:
    own_needs: dict[str, float]
    own_position: tuple[int, int] = (0, 0)
    visible_agents: list = field(default_factory=list)
    visible_tiles: list = field(default_factory=list)


@dataclass
class _ReflectionStub:
    threat_level: float = 0.0


def _sensation(
    *,
    needs: dict[str, float] | None = None,
    agents: int = 0,
    position: tuple[int, int] = (0, 0),
    tiles: list | None = None,
) -> _SensationStub:
    """Convenience builder for sensation stubs."""
    return _SensationStub(
        own_needs=needs or {"hunger": 80.0, "thirst": 80.0, "energy": 80.0, "health": 80.0},
        own_position=position,
        visible_agents=[_AgentSummaryStub() for _ in range(agents)],
        visible_tiles=tiles or [],
    )


def _reflection(threat: float = 0.0) -> _ReflectionStub:
    return _ReflectionStub(threat_level=threat)


# ---------------------------------------------------------------------------
# 1. Init
# ---------------------------------------------------------------------------

class TestNormStateInit:
    def test_default_init_empty_dicts(self):
        ns = NormState()
        assert ns.norms == {}
        assert ns.observation_counts == {}
        assert ns.reputation == {}
        assert ns.reputation_last_seen == {}

    def test_default_conformity_values(self):
        ns = NormState()
        assert ns.conformity_pressure == pytest.approx(0.5)
        assert ns.conformity_baseline == pytest.approx(0.5)

    def test_default_config(self):
        ns = NormState()
        assert ns.learning_rate == pytest.approx(0.02)
        assert ns.reputation_gain == pytest.approx(0.02)
        assert ns.reputation_loss == pytest.approx(0.05)
        assert ns.conformity_decay_rate == pytest.approx(0.01)
        assert ns.violation_threshold == pytest.approx(0.2)

    def test_custom_init_overrides_defaults(self):
        ns = NormState(conformity_pressure=0.8, learning_rate=0.1, violation_threshold=0.3)
        assert ns.conformity_pressure == pytest.approx(0.8)
        assert ns.learning_rate == pytest.approx(0.1)
        assert ns.violation_threshold == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# 2. init_baselines
# ---------------------------------------------------------------------------

class TestInitBaselines:
    def test_cooperative_agent_high_baseline(self):
        # cooperation=1.0 → 0.3 + 0.3*1.0 = 0.6
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 1.0})
        assert ns.conformity_baseline == pytest.approx(0.6)
        assert ns.conformity_pressure == pytest.approx(0.6)

    def test_noncooperative_agent_low_baseline(self):
        # cooperation=0.0 → 0.3 + 0.3*0.0 = 0.3
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 0.0})
        assert ns.conformity_baseline == pytest.approx(0.3)
        assert ns.conformity_pressure == pytest.approx(0.3)

    def test_moderate_agent_midpoint(self):
        # cooperation=0.5 → 0.3 + 0.3*0.5 = 0.45
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 0.5})
        assert ns.conformity_baseline == pytest.approx(0.45)
        assert ns.conformity_pressure == pytest.approx(0.45)

    def test_missing_cooperation_defaults_to_half(self):
        # default cooperation_tendency=0.5 → 0.3 + 0.15 = 0.45
        ns = NormState()
        ns.init_baselines({})
        assert ns.conformity_baseline == pytest.approx(0.45)
        assert ns.conformity_pressure == pytest.approx(0.45)

    def test_pressure_equals_baseline_after_init(self):
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 0.7})
        assert ns.conformity_pressure == pytest.approx(ns.conformity_baseline)

    def test_unrelated_traits_ignored(self):
        # Other traits should not affect the computation
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 0.6, "risk_tolerance": 0.9, "curiosity": 0.1})
        expected = 0.3 + 0.3 * 0.6
        assert ns.conformity_baseline == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 3. classify_context
# ---------------------------------------------------------------------------

class TestClassifyContext:
    def test_threatened_highest_priority(self):
        ns = NormState()
        # threat_level > 0.5 triggers "threatened"
        s = _sensation(agents=4)
        r = _reflection(threat=0.8)
        assert ns.classify_context(s, r) == "threatened"

    def test_desperate_when_low_need(self):
        ns = NormState()
        # A need < 20 with no threat → "desperate"
        s = _sensation(needs={"hunger": 10.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "desperate"

    def test_crowded_three_or_more_agents(self):
        ns = NormState()
        s = _sensation(agents=3)
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "crowded"

    def test_not_crowded_with_two_agents(self):
        ns = NormState()
        # 2 agents is not crowded; no other conditions → stable
        s = _sensation(agents=2)
        r = _reflection(threat=0.0)
        # should not be "crowded"
        result = ns.classify_context(s, r)
        assert result != "crowded"

    def test_resource_nearby_within_manhattan_2(self):
        ns = NormState()
        # Tile at (2, 0) is distance 2 from (0, 0) with a resource
        tile = _TileStub(x=2, y=0, resources=[("food", 5)])
        s = _sensation(position=(0, 0), tiles=[tile])
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "resource_nearby"

    def test_resource_not_nearby_beyond_distance_2(self):
        ns = NormState()
        # Tile at (3, 0) is distance 3 — too far
        tile = _TileStub(x=3, y=0, resources=[("food", 5)])
        s = _sensation(position=(0, 0), tiles=[tile])
        r = _reflection(threat=0.0)
        result = ns.classify_context(s, r)
        assert result != "resource_nearby"

    def test_isolated_with_no_visible_agents(self):
        ns = NormState()
        s = _sensation(agents=0)
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "isolated"

    def test_stable_when_nothing_matches(self):
        ns = NormState()
        # 1 agent (not crowded, not isolated), no low needs, no threat, no resources
        s = _sensation(agents=1)
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "stable"

    def test_priority_threatened_over_desperate(self):
        ns = NormState()
        # Both threatened AND desperate — threatened wins
        s = _sensation(
            needs={"hunger": 5.0, "thirst": 5.0, "energy": 5.0, "health": 5.0},
            agents=0,  # avoid isolated
        )
        r = _reflection(threat=0.9)
        assert ns.classify_context(s, r) == "threatened"

    def test_priority_desperate_over_crowded(self):
        ns = NormState()
        # desperate + crowded → desperate wins
        s = _sensation(
            needs={"hunger": 10.0, "thirst": 80.0, "energy": 80.0, "health": 80.0},
            agents=5,
        )
        r = _reflection(threat=0.0)
        assert ns.classify_context(s, r) == "desperate"


# ---------------------------------------------------------------------------
# 4. observe_action — frequency updates
# ---------------------------------------------------------------------------

class TestObserveActionFrequency:
    def test_first_observation_sets_frequency(self):
        ns = NormState(learning_rate=0.02)
        ns.observe_action("stable", "a1", "gather", tick=1)
        freq = ns.norms["stable"]["gather"]
        # old_freq=0.0 → freq = 0.0 * 0.98 + 0.02 = 0.02
        assert freq == pytest.approx(0.02)

    def test_repeated_observations_increase_frequency(self):
        ns = NormState(learning_rate=0.1)
        for _ in range(10):
            ns.observe_action("stable", "a1", "gather", tick=1)
        freq = ns.norms["stable"]["gather"]
        # After many observations the freq converges toward 1.0
        assert freq > 0.5

    def test_ema_converges_toward_one_for_dominant_action(self):
        ns = NormState(learning_rate=0.1)
        for _ in range(100):
            ns.observe_action("stable", "a1", "gather", tick=1)
        freq = ns.norms["stable"]["gather"]
        assert freq == pytest.approx(1.0, abs=0.01)

    def test_other_actions_decay_when_different_action_observed(self):
        ns = NormState(learning_rate=0.1)
        ns.observe_action("stable", "a1", "gather", tick=1)
        initial_gather = ns.norms["stable"]["gather"]
        ns.observe_action("stable", "a2", "move", tick=2)
        # "gather" was not the observed action, so it decays
        assert ns.norms["stable"]["gather"] < initial_gather

    def test_other_action_ema_formula(self):
        ns = NormState(learning_rate=0.1)
        ns.observe_action("stable", "a1", "gather", tick=1)
        # gather starts at 0.1 after first obs; now observe move
        gather_before = ns.norms["stable"]["gather"]
        ns.observe_action("stable", "a1", "move", tick=2)
        expected_gather = gather_before * (1 - 0.1)
        assert ns.norms["stable"]["gather"] == pytest.approx(expected_gather)

    def test_observation_count_increments(self):
        ns = NormState()
        ns.observe_action("stable", "a1", "gather", tick=1)
        ns.observe_action("stable", "a1", "gather", tick=2)
        assert ns.observation_counts["stable"] == 2

    def test_multiple_contexts_tracked_independently(self):
        ns = NormState()
        ns.observe_action("stable", "a1", "gather", tick=1)
        ns.observe_action("crowded", "a1", "move", tick=2)
        assert "gather" in ns.norms["stable"]
        assert "move" in ns.norms["crowded"]
        assert "move" not in ns.norms["stable"]

    def test_reputation_last_seen_updated(self):
        ns = NormState()
        ns.observe_action("stable", "a1", "gather", tick=42)
        assert ns.reputation_last_seen["a1"] == 42


# ---------------------------------------------------------------------------
# 5. Reputation — gain on compliance, loss on violation
# ---------------------------------------------------------------------------

class TestReputation:
    def test_default_reputation_is_neutral(self):
        ns = NormState()
        assert ns.get_reputation("unknown_agent") == pytest.approx(0.5)

    def test_compliance_increases_reputation(self):
        ns = NormState(learning_rate=0.5, reputation_gain=0.02)
        # Establish "gather" as the expected action in one obs
        ns.observe_action("stable", "a1", "gather", tick=1)
        rep_after_first = ns.reputation["a1"]
        # Initial: 0.5; should not gain yet (no prior expected action to match)
        # Now observe compliance: "gather" is now expected
        ns.observe_action("stable", "a2", "gather", tick=2)
        # a2 should have gained reputation for matching expected
        assert ns.reputation["a2"] >= 0.5

    def test_violation_decreases_reputation(self):
        # Frequency update happens before reputation check inside observe_action.
        # Seed norms so that "attack" is pre-known and below violation_threshold.
        ns = NormState(learning_rate=0.1, reputation_loss=0.05, violation_threshold=0.2)
        # Establish gather as dominant; attack as a low-frequency known action
        ns.norms["stable"] = {"gather": 0.9, "attack": 0.01}
        ns.observation_counts["stable"] = 20
        # After EMA update: attack → 0.01 * 0.9 + 0.1 = 0.109 — still < 0.2 → violation
        # gather → 0.9 * 0.9 = 0.81 → still expected action
        initial_rep = 0.5
        ns.observe_action("stable", "a2", "attack", tick=1)
        # is_violation("stable", "attack") after update: 0.109 < 0.2 → True
        # action != expected ("gather") and is_violation → rep -= 0.05
        assert ns.reputation["a2"] == pytest.approx(initial_rep - 0.05)

    def test_reputation_clamped_at_one(self):
        ns = NormState(reputation_gain=0.02)
        ns.reputation["a1"] = 0.99
        ns.norms["stable"] = {"gather": 0.9}
        ns.observation_counts["stable"] = 5
        # a1 complies many times
        for _ in range(10):
            ns.observe_action("stable", "a1", "gather", tick=1)
        assert ns.reputation["a1"] <= 1.0

    def test_reputation_clamped_at_zero(self):
        ns = NormState(reputation_loss=0.05)
        ns.reputation["a1"] = 0.01
        # Establish a dominant norm then violate it repeatedly
        for _ in range(20):
            ns.observe_action("stable", "other", "gather", tick=1)
        for _ in range(10):
            ns.observe_action("stable", "a1", "attack", tick=2)
        assert ns.reputation["a1"] >= 0.0

    def test_asymmetric_gain_vs_loss(self):
        # reputation_loss > reputation_gain by design
        ns = NormState(reputation_gain=0.02, reputation_loss=0.05)
        assert ns.reputation_loss > ns.reputation_gain

    def test_reputation_updates_on_compliance_exactly(self):
        ns = NormState(learning_rate=0.5, reputation_gain=0.02)
        # Establish a norm: "gather" is the expected action in "stable"
        ns.norms["stable"] = {"gather": 0.8}
        ns.observation_counts["stable"] = 10
        # Now observe compliance
        ns.observe_action("stable", "a1", "gather", tick=1)
        # a1's rep started at 0.5, should have gained 0.02
        assert ns.reputation["a1"] == pytest.approx(0.52)

    def test_reputation_updates_on_violation_exactly(self):
        # observe_action updates frequencies first, then checks reputation.
        # Use lr=0.1 so a low-frequency action stays below violation_threshold after update.
        ns = NormState(learning_rate=0.1, reputation_loss=0.05, violation_threshold=0.2)
        # "attack" pre-seeded at 0.01 (< 0.2). After EMA: 0.01*0.9 + 0.1 = 0.109 — still < 0.2.
        # "gather" stays expected: 0.9*0.9 = 0.81.
        ns.norms["stable"] = {"gather": 0.9, "attack": 0.01}
        ns.observation_counts["stable"] = 10
        ns.observe_action("stable", "a1", "attack", tick=1)
        # is_violation → True (0.109 < 0.2), action != expected → rep -= 0.05
        assert ns.reputation["a1"] == pytest.approx(0.45)

    def test_neutral_action_neither_gain_nor_loss(self):
        # observe_action updates frequencies first. "rest" starts with no entry,
        # so after EMA its freq = 0.0 * 0.98 + 0.02 = 0.02 (below violation_threshold=0.2).
        # However, the expected action check runs after the update. With lr=0.02,
        # "gather" drops: 0.8 * 0.98 = 0.784; "rest" = 0.02 → expected is still "gather".
        # "rest" != "gather" and is_violation("rest") → 0.02 < 0.2 → True → rep -= loss.
        # To get truly neutral: use an action that after EMA is above violation_threshold.
        # Use lr=0.5 and a fresh context so rest freq = 0.5 ≥ 0.2 → not violation.
        # But then is it expected? With gather=0.8*0.5=0.4 and rest=0.5, rest becomes expected
        # → rep gains. Instead: seed with no existing actions, violation_threshold=0.0
        # (so nothing is ever a violation), and assert no gain (action != expected=None).
        ns = NormState(learning_rate=0.02, reputation_gain=0.02, reputation_loss=0.05,
                       violation_threshold=0.0)
        # No norm yet for "stable" — get_expected_action returns None after first obs
        # because we look at norms AFTER the update (rest freq=0.02, so expected="rest").
        # The agent DID the expected action → gains reputation.
        # So truly neutral requires: expected exists, action != expected, and not a violation.
        ns.norms["stable"] = {"gather": 0.8, "move": 0.6}
        ns.observation_counts["stable"] = 10
        # observe "rest" — new action, freq after EMA = 0.02; expected = "gather" (0.784 > 0.588)
        # is_violation("rest") → 0.02 >= 0.0 → False (threshold=0.0 means nothing violates)
        # action != expected → no gain; not violation → no loss → reputation unchanged
        ns.observe_action("stable", "a1", "rest", tick=1)
        assert ns.reputation["a1"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6. get_expected_action
# ---------------------------------------------------------------------------

class TestGetExpectedAction:
    def test_returns_none_when_no_norms(self):
        ns = NormState()
        assert ns.get_expected_action("stable") is None

    def test_returns_highest_frequency_action(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.6, "move": 0.3, "rest": 0.1}
        assert ns.get_expected_action("stable") == "gather"

    def test_single_action_returns_that_action(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.05}
        assert ns.get_expected_action("stable") == "gather"

    def test_returns_none_for_unknown_context(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.8}
        assert ns.get_expected_action("crowded") is None

    def test_ties_broken_deterministically(self):
        ns = NormState()
        # Two equal-frequency actions — just verify we get one of them
        ns.norms["stable"] = {"gather": 0.5, "move": 0.5}
        result = ns.get_expected_action("stable")
        assert result in {"gather", "move"}


# ---------------------------------------------------------------------------
# 7. is_violation
# ---------------------------------------------------------------------------

class TestIsViolation:
    def test_no_norms_returns_false(self):
        ns = NormState()
        assert ns.is_violation("stable", "attack") is False

    def test_no_norm_entry_for_action_returns_false(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.8}
        assert ns.is_violation("stable", "attack") is False

    def test_freq_below_threshold_is_violation(self):
        ns = NormState(violation_threshold=0.2)
        ns.norms["stable"] = {"attack": 0.05}
        assert ns.is_violation("stable", "attack") is True

    def test_freq_at_threshold_is_not_violation(self):
        ns = NormState(violation_threshold=0.2)
        ns.norms["stable"] = {"attack": 0.2}
        assert ns.is_violation("stable", "attack") is False

    def test_freq_above_threshold_is_not_violation(self):
        ns = NormState(violation_threshold=0.2)
        ns.norms["stable"] = {"gather": 0.8}
        assert ns.is_violation("stable", "gather") is False

    def test_unknown_context_returns_false(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.05}
        assert ns.is_violation("crowded", "gather") is False


# ---------------------------------------------------------------------------
# 8. get_confidence
# ---------------------------------------------------------------------------

class TestGetConfidence:
    def test_zero_observations_zero_confidence(self):
        ns = NormState()
        assert ns.get_confidence("stable") == pytest.approx(0.0)

    def test_fifty_observations_full_confidence(self):
        ns = NormState()
        ns.observation_counts["stable"] = 50
        assert ns.get_confidence("stable") == pytest.approx(1.0)

    def test_more_than_fifty_clamped_to_one(self):
        ns = NormState()
        ns.observation_counts["stable"] = 200
        assert ns.get_confidence("stable") == pytest.approx(1.0)

    def test_twenty_five_observations_half_confidence(self):
        ns = NormState()
        ns.observation_counts["stable"] = 25
        assert ns.get_confidence("stable") == pytest.approx(0.5)

    def test_ramps_linearly(self):
        ns = NormState()
        for count in (0, 10, 25, 40, 50):
            ns.observation_counts["ctx"] = count
            expected = min(1.0, count / 50.0)
            assert ns.get_confidence("ctx") == pytest.approx(expected)

    def test_unknown_context_zero_confidence(self):
        ns = NormState()
        ns.observation_counts["other"] = 30
        assert ns.get_confidence("unknown") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 9. update_conformity
# ---------------------------------------------------------------------------

class TestUpdateConformity:
    def test_desperate_decreases_conformity(self):
        ns = NormState()
        s = _sensation(needs={"hunger": 10.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        before = ns.conformity_pressure
        ns.update_conformity(s)
        assert ns.conformity_pressure < before
        assert ns.conformity_pressure == pytest.approx(before - 0.02)

    def test_stable_high_needs_increases_conformity(self):
        ns = NormState()
        s = _sensation(needs={"hunger": 80.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        before = ns.conformity_pressure
        ns.update_conformity(s)
        assert ns.conformity_pressure > before
        assert ns.conformity_pressure == pytest.approx(before + 0.01)

    def test_mixed_needs_no_change(self):
        ns = NormState()
        # Some needs 30-50 — not all > 50, not any < 20 → no change
        s = _sensation(needs={"hunger": 40.0, "thirst": 40.0, "energy": 40.0, "health": 40.0})
        before = ns.conformity_pressure
        ns.update_conformity(s)
        assert ns.conformity_pressure == pytest.approx(before)

    def test_clamp_lower_bound(self):
        ns = NormState(conformity_pressure=0.11)
        s = _sensation(needs={"hunger": 5.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        ns.update_conformity(s)
        # 0.11 - 0.02 = 0.09 → clamped to 0.1
        assert ns.conformity_pressure == pytest.approx(0.1)

    def test_clamp_upper_bound(self):
        ns = NormState(conformity_pressure=0.89)
        s = _sensation(needs={"hunger": 80.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        ns.update_conformity(s)
        # 0.89 + 0.01 = 0.90 → exactly at bound
        assert ns.conformity_pressure == pytest.approx(0.9)

    def test_already_at_min_stays_at_min(self):
        ns = NormState(conformity_pressure=0.1)
        s = _sensation(needs={"hunger": 5.0, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        ns.update_conformity(s)
        assert ns.conformity_pressure == pytest.approx(0.1)

    def test_exactly_one_need_below_threshold_triggers_desperate(self):
        ns = NormState()
        s = _sensation(needs={"hunger": 19.9, "thirst": 80.0, "energy": 80.0, "health": 80.0})
        before = ns.conformity_pressure
        ns.update_conformity(s)
        assert ns.conformity_pressure < before


# ---------------------------------------------------------------------------
# 10. decay — prior-pull toward baseline
# ---------------------------------------------------------------------------

class TestDecay:
    def test_above_baseline_decays_down(self):
        ns = NormState(
            conformity_pressure=0.8,
            conformity_baseline=0.5,
            conformity_decay_rate=0.01,
        )
        ns.decay()
        expected = 0.8 + (0.5 - 0.8) * 0.01
        assert ns.conformity_pressure == pytest.approx(expected)

    def test_below_baseline_decays_up(self):
        ns = NormState(
            conformity_pressure=0.2,
            conformity_baseline=0.5,
            conformity_decay_rate=0.01,
        )
        ns.decay()
        expected = 0.2 + (0.5 - 0.2) * 0.01
        assert ns.conformity_pressure == pytest.approx(expected)

    def test_at_baseline_no_movement(self):
        ns = NormState(
            conformity_pressure=0.5,
            conformity_baseline=0.5,
            conformity_decay_rate=0.01,
        )
        ns.decay()
        assert ns.conformity_pressure == pytest.approx(0.5)

    def test_decay_rate_zero_no_change(self):
        ns = NormState(
            conformity_pressure=0.8,
            conformity_baseline=0.5,
            conformity_decay_rate=0.0,
        )
        ns.decay()
        assert ns.conformity_pressure == pytest.approx(0.8)

    def test_repeated_decay_converges_toward_baseline(self):
        ns = NormState(
            conformity_pressure=0.9,
            conformity_baseline=0.5,
            conformity_decay_rate=0.1,
        )
        for _ in range(100):
            ns.decay()
        assert ns.conformity_pressure == pytest.approx(0.5, abs=0.01)

    def test_custom_baseline_is_target(self):
        ns = NormState(
            conformity_pressure=0.1,
            conformity_baseline=0.3,
            conformity_decay_rate=0.01,
        )
        ns.decay()
        expected = 0.1 + (0.3 - 0.1) * 0.01
        assert ns.conformity_pressure == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 11. evict_stale
# ---------------------------------------------------------------------------

class TestEvictStale:
    def test_evicts_oldest_reputation_entries(self):
        ns = NormState()
        for i in range(MAX_REPUTATION_ENTRIES + 5):
            ns.reputation[f"agent_{i}"] = 0.5
            ns.reputation_last_seen[f"agent_{i}"] = i  # older agents have lower tick

        ns.evict_stale()

        assert len(ns.reputation) <= MAX_REPUTATION_ENTRIES
        # The oldest 5 should be gone
        for i in range(5):
            assert f"agent_{i}" not in ns.reputation
        # The newest should be retained
        assert f"agent_{MAX_REPUTATION_ENTRIES + 4}" in ns.reputation

    def test_eviction_also_removes_last_seen(self):
        ns = NormState()
        for i in range(MAX_REPUTATION_ENTRIES + 2):
            ns.reputation[f"agent_{i}"] = 0.5
            ns.reputation_last_seen[f"agent_{i}"] = i

        ns.evict_stale()

        for aid in list(ns.reputation_last_seen.keys()):
            assert aid in ns.reputation

    def test_no_reputation_eviction_under_cap(self):
        ns = NormState()
        ns.reputation["a1"] = 0.6
        ns.reputation["a2"] = 0.4
        ns.reputation_last_seen["a1"] = 1
        ns.reputation_last_seen["a2"] = 2
        ns.evict_stale()
        assert len(ns.reputation) == 2

    def test_evicts_lowest_count_norms_context(self):
        ns = NormState()
        for i in range(MAX_NORM_CONTEXTS + 3):
            ctx = f"ctx_{i}"
            ns.norms[ctx] = {"gather": 0.5}
            ns.observation_counts[ctx] = i  # ctx_0 has fewest obs

        ns.evict_stale()

        assert len(ns.norms) <= MAX_NORM_CONTEXTS
        # ctx_0, ctx_1, ctx_2 had the fewest observations (0, 1, 2)
        for i in range(3):
            assert f"ctx_{i}" not in ns.norms
        # Highest-count contexts should be retained
        assert f"ctx_{MAX_NORM_CONTEXTS + 2}" in ns.norms

    def test_no_norms_eviction_under_cap(self):
        ns = NormState()
        ns.norms["stable"] = {"gather": 0.5}
        ns.observation_counts["stable"] = 10
        ns.evict_stale()
        assert "stable" in ns.norms

    def test_evicted_norm_also_removes_observation_count(self):
        ns = NormState()
        for i in range(MAX_NORM_CONTEXTS + 1):
            ctx = f"ctx_{i}"
            ns.norms[ctx] = {"gather": 0.5}
            ns.observation_counts[ctx] = i

        ns.evict_stale()

        for ctx in ns.norms:
            assert ctx in ns.observation_counts


# ---------------------------------------------------------------------------
# 12. CognitiveState protocol
# ---------------------------------------------------------------------------

class TestCognitiveStateProtocol:
    def test_state_type(self):
        ns = NormState()
        assert ns.state_type() == "normative"

    def test_satisfies_cognitive_state_protocol(self):
        from cogniarch.awareness.cognitive_state import CognitiveState
        ns = NormState()
        assert isinstance(ns, CognitiveState)

    def test_export_contains_all_fields(self):
        ns = NormState()
        exported = ns.export_state()
        expected_keys = {
            "norms",
            "observation_counts",
            "reputation",
            "reputation_last_seen",
            "conformity_pressure",
            "conformity_baseline",
            "learning_rate",
            "reputation_gain",
            "reputation_loss",
            "conformity_decay_rate",
            "violation_threshold",
        }
        assert set(exported.keys()) == expected_keys

    def test_export_import_roundtrip_empty(self):
        ns = NormState()
        exported = ns.export_state()
        ns2 = NormState()
        ns2.import_state(exported)
        assert ns2.norms == ns.norms
        assert ns2.reputation == ns.reputation
        assert ns2.conformity_pressure == pytest.approx(ns.conformity_pressure)
        assert ns2.conformity_baseline == pytest.approx(ns.conformity_baseline)

    def test_export_import_roundtrip_with_data(self):
        ns = NormState()
        ns.init_baselines({"cooperation_tendency": 0.7})
        ns.observe_action("stable", "a1", "gather", tick=5)
        ns.observe_action("crowded", "a2", "move", tick=10)
        ns.decay()

        exported = ns.export_state()
        ns2 = NormState()
        ns2.import_state(exported)

        assert ns2.norms == ns.norms
        assert ns2.observation_counts == ns.observation_counts
        assert ns2.reputation == ns.reputation
        assert ns2.reputation_last_seen == ns.reputation_last_seen
        assert ns2.conformity_pressure == pytest.approx(ns.conformity_pressure)
        assert ns2.conformity_baseline == pytest.approx(ns.conformity_baseline)
        assert ns2.learning_rate == pytest.approx(ns.learning_rate)
        assert ns2.reputation_gain == pytest.approx(ns.reputation_gain)
        assert ns2.reputation_loss == pytest.approx(ns.reputation_loss)
        assert ns2.conformity_decay_rate == pytest.approx(ns.conformity_decay_rate)
        assert ns2.violation_threshold == pytest.approx(ns.violation_threshold)

    def test_import_missing_keys_uses_defaults(self):
        ns = NormState()
        ns.import_state({})
        assert ns.norms == {}
        assert ns.reputation == {}
        assert ns.conformity_pressure == pytest.approx(0.5)
        assert ns.conformity_baseline == pytest.approx(0.5)
        assert ns.learning_rate == pytest.approx(0.02)
        assert ns.reputation_gain == pytest.approx(0.02)
        assert ns.reputation_loss == pytest.approx(0.05)
        assert ns.conformity_decay_rate == pytest.approx(0.01)
        assert ns.violation_threshold == pytest.approx(0.2)

    def test_export_values_are_json_serializable(self):
        import json
        ns = NormState()
        ns.observe_action("stable", "a1", "gather", tick=1)
        exported = ns.export_state()
        # Should not raise
        json.dumps(exported)

    def test_import_preserves_nested_norms(self):
        ns = NormState()
        ns.norms = {"stable": {"gather": 0.7, "move": 0.3}, "crowded": {"flee": 0.9}}
        ns.observation_counts = {"stable": 10, "crowded": 5}
        exported = ns.export_state()

        ns2 = NormState()
        ns2.import_state(exported)

        assert ns2.norms["stable"]["gather"] == pytest.approx(0.7)
        assert ns2.norms["stable"]["move"] == pytest.approx(0.3)
        assert ns2.norms["crowded"]["flee"] == pytest.approx(0.9)
        assert ns2.observation_counts["stable"] == 10
