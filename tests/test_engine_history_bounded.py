"""Tests for bounded tick history to prevent OOM."""

from collections import deque

from cogniarch.simulation.engine import SimulationState


def test_history_is_bounded():
    """SimulationState.history should be a deque with maxlen."""
    state = SimulationState()
    assert isinstance(state.history, deque)
    assert state.history.maxlen is not None
    assert state.history.maxlen <= 100


def test_history_drops_old_entries():
    """History should drop oldest entries when full."""
    state = SimulationState()
    maxlen = state.history.maxlen

    for i in range(maxlen + 50):
        state.history.append({"tick": i})

    assert len(state.history) == maxlen
    assert state.history[0]["tick"] == 50
    assert state.history[-1]["tick"] == maxlen + 49
