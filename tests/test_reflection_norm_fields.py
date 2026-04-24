"""Tests for normative metadata fields on Reflection."""

from cogniarch.awareness.types import Reflection


def test_reflection_has_norm_conformity_field():
    r = Reflection(last_action_succeeded=True, need_trends={})
    assert r.norm_conformity is None


def test_reflection_has_norm_violation_observed_field():
    r = Reflection(last_action_succeeded=True, need_trends={})
    assert r.norm_violation_observed is None


def test_reflection_accepts_norm_values():
    r = Reflection(
        last_action_succeeded=True,
        need_trends={},
        norm_conformity=0.7,
        norm_violation_observed=True,
    )
    assert r.norm_conformity == 0.7
    assert r.norm_violation_observed is True


def test_norm_fields_independent_of_affective():
    r = Reflection(
        last_action_succeeded=True,
        need_trends={},
        emotional_valence=-0.3,
        regulation_level=0.5,
        norm_conformity=0.8,
        norm_violation_observed=False,
    )
    assert r.emotional_valence == -0.3
    assert r.norm_conformity == 0.8
