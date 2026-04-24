"""Tests for EmotionalRegulation deliberation strategy."""

import pytest
from cogniarch.awareness.deliberation import EmotionalRegulation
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
        threat_level=0.5,
        opportunity_score=0.5,
        combat_affordance=0.6,
        sharing_affordance=0.5,
        social_affordance=0.5,
        rest_affordance=0.5,
        explore_affordance=0.4,
    )
    defaults.update(kwargs)
    return Reflection(**defaults)


class TestShouldEscalate:
    def test_no_escalation_when_well_regulated(self):
        """High regulation level suppresses escalation even with extreme valence."""
        delib = EmotionalRegulation(intensity_threshold=0.3, regulation_threshold=0.5)
        reflection = _make_reflection(regulation_level=1.0, emotional_valence=-0.8)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_depleted_but_calm(self):
        """Depleted regulation alone is not enough — valence must also be high."""
        delib = EmotionalRegulation(intensity_threshold=0.3, regulation_threshold=0.5)
        reflection = _make_reflection(regulation_level=0.1, emotional_valence=0.1)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_escalates_when_depleted_and_negative_valence(self):
        """Both conditions met: low regulation + high negative valence."""
        delib = EmotionalRegulation(intensity_threshold=0.3, regulation_threshold=0.5)
        reflection = _make_reflection(regulation_level=0.2, emotional_valence=-0.5)
        assert delib.should_escalate(_make_sensation(), reflection) is True

    def test_escalates_when_depleted_and_positive_valence(self):
        """Both conditions met: low regulation + high positive valence."""
        delib = EmotionalRegulation(intensity_threshold=0.3, regulation_threshold=0.5)
        reflection = _make_reflection(regulation_level=0.2, emotional_valence=0.6)
        assert delib.should_escalate(_make_sensation(), reflection) is True

    def test_no_escalation_when_metadata_is_none(self):
        """Non-affective architectures produce None fields — must not escalate."""
        delib = EmotionalRegulation()
        reflection = _make_reflection()  # emotional_valence and regulation_level default to None
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_only_valence_is_none(self):
        """Missing valence alone prevents escalation."""
        delib = EmotionalRegulation(regulation_threshold=0.5)
        reflection = _make_reflection(regulation_level=0.1, emotional_valence=None)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_when_only_regulation_is_none(self):
        """Missing regulation alone prevents escalation."""
        delib = EmotionalRegulation(intensity_threshold=0.3)
        reflection = _make_reflection(regulation_level=None, emotional_valence=-0.9)
        assert delib.should_escalate(_make_sensation(), reflection) is False


class TestDeliberate:
    def test_dampens_threat_when_can_regulate(self):
        """Regulation available → threat is dampened by 0.85 factor."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            threat_level=0.8, regulation_level=0.6, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.threat_level == pytest.approx(0.8 * 0.85)

    def test_dampens_combat_when_can_regulate(self):
        """Regulation available → combat affordance is dampened by 0.9 factor."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            combat_affordance=0.6, regulation_level=0.6, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.combat_affordance == pytest.approx(0.6 * 0.9)

    def test_boosts_explore_when_can_regulate(self):
        """Regulation available → explore affordance gains +0.05."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            explore_affordance=0.4, regulation_level=0.6, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.explore_affordance == pytest.approx(min(1.0, 0.4 + 0.05))

    def test_explore_capped_at_one_when_regulating(self):
        """Explore boost is capped at 1.0."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            explore_affordance=0.99, regulation_level=0.6, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.explore_affordance == pytest.approx(1.0)

    def test_amplifies_threat_when_exhausted_and_negative_valence(self):
        """Exhausted regulation + negative valence → threat amplified by +0.15."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            threat_level=0.5, regulation_level=0.05, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.threat_level == pytest.approx(min(1.0, 0.5 + 0.15))

    def test_threat_capped_at_one_when_exhausted(self):
        """Threat amplification is capped at 1.0."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            threat_level=0.95, regulation_level=0.05, emotional_valence=-0.5
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.threat_level == pytest.approx(1.0)

    def test_amplifies_sharing_when_exhausted_and_positive_valence(self):
        """Exhausted regulation + positive valence → sharing affordance gets +0.1."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            sharing_affordance=0.5, regulation_level=0.05, emotional_valence=0.6
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.sharing_affordance == pytest.approx(min(1.0, 0.5 + 0.1))

    def test_no_amplification_when_exhausted_and_neutral_valence(self):
        """Exhausted regulation + valence in neutral zone → affordances unchanged."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            threat_level=0.5,
            sharing_affordance=0.5,
            regulation_level=0.05,
            emotional_valence=0.1,  # between -0.2 and 0.2
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.threat_level == pytest.approx(0.5)
        assert result.sharing_affordance == pytest.approx(0.5)

    def test_regulation_deducted_in_output(self):
        """regulation_level is reduced by regulation_cost when System 2 fires."""
        delib = EmotionalRegulation()  # regulation_cost=0.1
        reflection = _make_reflection(
            emotional_valence=-0.4, regulation_level=0.3
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.emotional_valence == pytest.approx(-0.4)
        # 0.3 > 0.1 (cost), so regulation is spent: 0.3 - 0.1 = 0.2
        assert result.regulation_level == pytest.approx(0.2)

    def test_preserves_affective_metadata_when_none(self):
        """None metadata is forwarded unchanged (non-affective architecture path)."""
        delib = EmotionalRegulation()
        reflection = _make_reflection()  # emotional_valence=None, regulation_level=None
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.emotional_valence is None
        assert result.regulation_level is None

    def test_preserves_unrelated_affordances(self):
        """social_affordance, rest_affordance, opportunity_score pass through untouched."""
        delib = EmotionalRegulation(regulation_cost=0.1)
        reflection = _make_reflection(
            social_affordance=0.7,
            rest_affordance=0.3,
            opportunity_score=0.6,
            regulation_level=0.6,
            emotional_valence=-0.5,
        )
        result = delib.deliberate(FakeAgent(), _make_sensation(), reflection)
        assert result.social_affordance == pytest.approx(0.7)
        assert result.rest_affordance == pytest.approx(0.3)
        assert result.opportunity_score == pytest.approx(0.6)
