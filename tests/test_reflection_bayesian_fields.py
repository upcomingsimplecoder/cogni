"""Tests for Bayesian metadata fields on Reflection."""

from cogniarch.awareness.types import Reflection


def test_reflection_bayesian_fields_default_none():
    r = Reflection(last_action_succeeded=True, need_trends={"hunger": "stable"})
    assert r.belief_entropy is None
    assert r.threat_variance is None


def test_reflection_bayesian_fields_set():
    r = Reflection(
        last_action_succeeded=True,
        need_trends={"hunger": "stable"},
        belief_entropy=0.8,
        threat_variance=0.15,
    )
    assert r.belief_entropy == 0.8
    assert r.threat_variance == 0.15


def test_existing_fields_unchanged():
    """Ensure adding new fields doesn't break existing Reflection construction."""
    r = Reflection(
        last_action_succeeded=False,
        need_trends={"hunger": "declining", "thirst": "stable"},
        threat_level=0.7,
        opportunity_score=0.4,
        combat_affordance=0.6,
        sharing_affordance=0.3,
        social_affordance=0.5,
        rest_affordance=0.4,
        explore_affordance=0.7,
        urgency_modifier=-0.1,
    )
    assert r.threat_level == 0.7
    assert r.combat_affordance == 0.6
    assert r.belief_entropy is None  # Still None when not set
