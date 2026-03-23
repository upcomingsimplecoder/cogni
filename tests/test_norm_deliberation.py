"""Tests for NormDeliberation deliberation strategy."""

import pytest
from cogniarch.awareness.deliberation import NormDeliberation
from cogniarch.awareness.types import Reflection, Sensation


class FakeAgent:
    agent_id = "a1"
    profile = None


def _make_sensation():
    return Sensation(
        tick=1,
        own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 100},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
    )


def _make_reflection(**kwargs):
    defaults = dict(
        last_action_succeeded=True,
        need_trends={"hunger": "stable"},
        threat_level=0.4,
        opportunity_score=0.5,
        combat_affordance=0.6,
        sharing_affordance=0.5,
        social_affordance=0.6,
        rest_affordance=0.4,
        explore_affordance=0.3,
    )
    defaults.update(kwargs)
    return Reflection(**defaults)


class TestShouldEscalate:
    def test_no_escalation_when_no_violation_observed(self):
        """Violation flag False — no escalation even with high conformity."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=False, norm_conformity=0.9)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_violation_but_low_conformity(self):
        """Agent doesn't care about norms — violation doesn't trigger escalation."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=True, norm_conformity=0.3)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_escalates_when_violation_and_high_conformity(self):
        """Both conditions met: violation observed AND conformity above threshold."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=True, norm_conformity=0.8)
        assert delib.should_escalate(_make_sensation(), reflection) is True

    def test_no_escalation_when_metadata_is_none(self):
        """Non-normative architecture leaves both fields None — must not escalate."""
        delib = NormDeliberation()
        reflection = _make_reflection()  # norm fields absent → None
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_only_violation_is_none(self):
        """Missing violation flag alone prevents escalation."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=None, norm_conformity=0.9)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_only_conformity_is_none(self):
        """Missing conformity alone prevents escalation."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=True, norm_conformity=None)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_at_conformity_threshold_boundary(self):
        """Conformity exactly at threshold is not strictly above it — no escalation."""
        delib = NormDeliberation(conformity_threshold=0.5)
        reflection = _make_reflection(norm_violation_observed=True, norm_conformity=0.5)
        assert delib.should_escalate(_make_sensation(), reflection) is False


class TestDeliberate:
    def test_dampens_sharing_affordance(self):
        """System 2 reduces sharing scaled by conformity — don't share with violators."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            sharing_affordance=0.5, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        # sharing *= (1 - 0.2 * 0.8) = 0.5 * 0.84 = 0.42
        assert result.sharing_affordance == pytest.approx(0.5 * (1 - 0.2 * 0.8))

    def test_boosts_social_affordance(self):
        """System 2 boosts social affordance — seek norm-followers instead."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            social_affordance=0.6, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        # social *= (1 + 0.1 * 0.8) = 0.6 * 1.08 = 0.648
        assert result.social_affordance == pytest.approx(0.6 * (1 + 0.1 * 0.8))

    def test_boosts_explore_affordance(self):
        """System 2 boosts exploration scaled by conformity — move away from violations."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            explore_affordance=0.3, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        # explore += 0.05 * 0.8 = 0.3 + 0.04 = 0.34
        assert result.explore_affordance == pytest.approx(0.3 + 0.05 * 0.8)

    def test_explore_capped_at_one(self):
        """Explore boost is capped at 1.0."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            explore_affordance=0.98, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.explore_affordance == pytest.approx(1.0)

    def test_combat_affordance_unchanged(self):
        """combat_affordance passes through unmodified — norm response is social, not violent."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            combat_affordance=0.6, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.combat_affordance == pytest.approx(0.6)

    def test_preserves_norm_metadata_violation_true(self):
        """norm_violation_observed=True is forwarded in the output Reflection."""
        delib = NormDeliberation()
        reflection = _make_reflection(norm_violation_observed=True, norm_conformity=0.8)
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.norm_violation_observed is True
        assert result.norm_conformity == pytest.approx(0.8)

    def test_preserves_norm_metadata_when_none(self):
        """None norm fields from non-normative architectures are forwarded unchanged."""
        delib = NormDeliberation()
        reflection = _make_reflection()  # norm fields absent → None
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.norm_violation_observed is None
        assert result.norm_conformity is None

    def test_threat_level_unchanged(self):
        """threat_level is not modified — norm violations affect social, not threat."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            threat_level=0.4, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.threat_level == pytest.approx(0.4)

    def test_rest_affordance_unchanged(self):
        """rest_affordance passes through unmodified."""
        delib = NormDeliberation()
        reflection = _make_reflection(
            rest_affordance=0.4, norm_violation_observed=True, norm_conformity=0.8
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.rest_affordance == pytest.approx(0.4)
