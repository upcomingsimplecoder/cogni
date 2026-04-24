"""Tests for affective metadata fields on Reflection."""

from cogniarch.awareness.types import Reflection


def test_reflection_has_emotional_valence_field():
    r = Reflection(last_action_succeeded=True, need_trends={})
    assert r.emotional_valence is None


def test_reflection_has_regulation_level_field():
    r = Reflection(last_action_succeeded=True, need_trends={})
    assert r.regulation_level is None


def test_reflection_accepts_affective_values():
    r = Reflection(
        last_action_succeeded=True,
        need_trends={},
        emotional_valence=-0.3,
        regulation_level=0.7,
    )
    assert r.emotional_valence == -0.3
    assert r.regulation_level == 0.7
