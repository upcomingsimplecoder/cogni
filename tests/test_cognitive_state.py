"""Tests for the CognitiveState protocol."""

from cogniarch.awareness.cognitive_state import CognitiveState


class DummyState:
    """Minimal CognitiveState implementation for testing."""

    def __init__(self):
        self.data = {"key": "value"}

    def export_state(self) -> dict:
        return dict(self.data)

    def import_state(self, data: dict) -> None:
        self.data = dict(data)

    def state_type(self) -> str:
        return "dummy"


def test_dummy_satisfies_protocol():
    state = DummyState()
    assert isinstance(state, CognitiveState)


def test_export_import_roundtrip():
    state = DummyState()
    exported = state.export_state()
    new_state = DummyState()
    new_state.import_state(exported)
    assert new_state.data == state.data


def test_state_type():
    state = DummyState()
    assert state.state_type() == "dummy"
