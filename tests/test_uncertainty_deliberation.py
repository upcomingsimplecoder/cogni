"""Tests for UncertaintyDeliberation."""

from cogniarch.awareness.deliberation import UncertaintyDeliberation
from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.simulation.entities import Agent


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
        threat_level=0.3,
        opportunity_score=0.5,
        combat_affordance=0.7,
        sharing_affordance=0.5,
        social_affordance=0.5,
        rest_affordance=0.5,
        explore_affordance=0.5,
    )
    defaults.update(kwargs)
    return Reflection(**defaults)


class TestShouldEscalate:
    def test_escalates_on_high_entropy(self):
        delib = UncertaintyDeliberation(entropy_threshold=0.7)
        reflection = _make_reflection(belief_entropy=0.8)
        assert delib.should_escalate(_make_sensation(), reflection) is True

    def test_no_escalation_on_low_entropy(self):
        delib = UncertaintyDeliberation(entropy_threshold=0.7)
        reflection = _make_reflection(belief_entropy=0.3)
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_escalates_on_high_variance(self):
        delib = UncertaintyDeliberation(variance_threshold=0.15)
        reflection = _make_reflection(threat_variance=0.2)
        assert delib.should_escalate(_make_sensation(), reflection) is True

    def test_no_escalation_when_fields_none(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection()
        assert delib.should_escalate(_make_sensation(), reflection) is False

    def test_no_escalation_on_low_variance(self):
        delib = UncertaintyDeliberation(variance_threshold=0.15)
        reflection = _make_reflection(threat_variance=0.05)
        assert delib.should_escalate(_make_sensation(), reflection) is False


class TestDeliberate:
    def test_dampens_threat(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection(threat_level=0.8, belief_entropy=0.9)
        agent = Agent()
        refined = delib.deliberate(agent, _make_sensation(), reflection)
        assert refined.threat_level < 0.8
        assert refined.threat_level == 0.8 * 0.8

    def test_dampens_combat(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection(combat_affordance=0.7, belief_entropy=0.9)
        agent = Agent()
        refined = delib.deliberate(agent, _make_sensation(), reflection)
        assert refined.combat_affordance < 0.7

    def test_boosts_exploration(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection(explore_affordance=0.5, belief_entropy=0.9)
        agent = Agent()
        refined = delib.deliberate(agent, _make_sensation(), reflection)
        assert refined.explore_affordance > 0.5
        assert refined.explore_affordance == min(1.0, 0.5 + 0.1)

    def test_preserves_bayesian_fields(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection(belief_entropy=0.8, threat_variance=0.2)
        agent = Agent()
        refined = delib.deliberate(agent, _make_sensation(), reflection)
        assert refined.belief_entropy == 0.8
        assert refined.threat_variance == 0.2

    def test_preserves_sharing_social_rest(self):
        delib = UncertaintyDeliberation()
        reflection = _make_reflection(
            sharing_affordance=0.6, social_affordance=0.4, rest_affordance=0.3,
            belief_entropy=0.9,
        )
        agent = Agent()
        refined = delib.deliberate(agent, _make_sensation(), reflection)
        assert refined.sharing_affordance == 0.6
        assert refined.social_affordance == 0.4
        assert refined.rest_affordance == 0.3
