"""Tests that dashboard includes enriched data for all lenses."""

from unittest.mock import MagicMock

from cogniarch.visualization.dashboard import DashboardGenerator


def _make_snapshot(**kwargs):
    """Create a mock AgentSnapshot with defaults."""
    defaults = {
        "agent_id": "a1",
        "agent_name": "Agent-1",
        "archetype": "survivalist",
        "tick": 0,
        "position": [5, 5],
        "alive": True,
        "hunger": 80.0,
        "thirst": 75.0,
        "energy": 90.0,
        "health": 100.0,
        "action_type": "move",
        "action_succeeded": True,
        "inventory": {},
        "internal_monologue": "exploring",
        "intention": {"primary_goal": "explore"},
        "cultural_learning_style": None,
        "cultural_group_id": -1,
        "cultural_repertoire": {},
        "transmission_events_this_tick": 0,
    }
    defaults.update(kwargs)
    snap = MagicMock()
    for k, v in defaults.items():
        setattr(snap, k, v)
    return snap


def test_compact_tick_data_includes_cognitive_fields():
    """Cognitive lens needs sensation/reflection summaries."""
    snap = _make_snapshot(
        sensation_summary="3 agents visible",
        reflection_threat=0.7,
        reflection_opportunity=0.4,
    )
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "cognitive" in agent_data
    assert agent_data["cognitive"]["threat"] == 0.7
    assert agent_data["cognitive"]["opportunity"] == 0.4


def test_compact_tick_data_includes_social_fields():
    """Social lens needs relationship data."""
    snap = _make_snapshot(
        social_relationships={"a2": {"trust": 0.9, "interaction_count": 3}},
    )
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "social" in agent_data
    assert "a2" in agent_data["social"]


def test_compact_tick_data_no_cognitive_when_missing():
    """Should not include cognitive block if data is absent."""
    snap = _make_snapshot()
    del snap.reflection_threat  # Remove attribute entirely
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "cognitive" not in agent_data


def test_compact_tick_data_no_social_when_empty():
    """Should not include social block if relationships empty."""
    snap = _make_snapshot(social_relationships={})
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "social" not in agent_data
