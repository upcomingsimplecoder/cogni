"""Tests for ToM persistence, effectiveness engine persistence, and trajectory recording."""

from collections import deque

import pytest

from cogniarch.effectiveness.scoring import EffectivenessEngine
from cogniarch.theory_of_mind.agent_model import AgentModel, MindState
from cogniarch.trajectory.schema import AgentSnapshot


class TestAgentModelSerialization:
    """Test AgentModel.to_dict() / from_dict() round-trip."""

    def test_basic_roundtrip(self):
        """Test serialization and deserialization of AgentModel."""
        # Create a model with non-default values
        model = AgentModel(agent_id="agent_123")
        model.estimated_traits["cooperation_tendency"] = 0.8
        model.trait_confidence["cooperation_tendency"] = 0.6
        model.record_action("gather")
        model.record_action("gather")
        model.record_action("share")
        model.estimated_needs = {"hunger": 0.7, "thirst": 0.4}
        model.estimated_disposition = 0.5
        model.predicted_next_action = "gather"
        model.prediction_accuracy = 0.75
        model.ticks_observed = 42
        model.last_observed_tick = 100
        model.last_observed_position = (5, 7)
        model.times_helped_me = 3
        model.times_attacked_me = 1
        model.times_i_helped = 2
        model.times_i_attacked = 0

        # Serialize
        data = model.to_dict()

        # Verify serialization contains expected keys
        assert data["agent_id"] == "agent_123"
        assert data["estimated_traits"]["cooperation_tendency"] == 0.8
        assert data["trait_confidence"]["cooperation_tendency"] == 0.6
        assert "gather" in data["action_distribution"]
        assert data["estimated_disposition"] == 0.5
        assert data["prediction_accuracy"] == 0.75
        assert data["last_observed_position"] == [5, 7]
        assert data["times_helped_me"] == 3

        # Deserialize
        restored = AgentModel.from_dict(data)

        # Verify all fields match
        assert restored.agent_id == model.agent_id
        assert restored.estimated_traits == model.estimated_traits
        assert restored.trait_confidence == model.trait_confidence
        assert list(restored.action_history) == list(model.action_history)
        assert restored.action_distribution == model.action_distribution
        assert restored.estimated_needs == model.estimated_needs
        assert restored.estimated_disposition == model.estimated_disposition
        assert restored.predicted_next_action == model.predicted_next_action
        assert restored.prediction_accuracy == model.prediction_accuracy
        assert restored.ticks_observed == model.ticks_observed
        assert restored.last_observed_tick == model.last_observed_tick
        assert restored.last_observed_position == model.last_observed_position
        assert restored.times_helped_me == model.times_helped_me
        assert restored.times_attacked_me == model.times_attacked_me
        assert restored.times_i_helped == model.times_i_helped
        assert restored.times_i_attacked == model.times_i_attacked

    def test_empty_model_roundtrip(self):
        """Test serialization of a fresh AgentModel with minimal data."""
        model = AgentModel(agent_id="agent_empty")

        data = model.to_dict()
        restored = AgentModel.from_dict(data)

        assert restored.agent_id == "agent_empty"
        assert restored.estimated_disposition == 0.0
        assert restored.prediction_accuracy == 0.5
        assert restored.ticks_observed == 0
        assert restored.last_observed_position is None

    def test_action_history_maxlen_preserved(self):
        """Test that action_history deque maxlen is preserved during deserialization."""
        model = AgentModel(agent_id="agent_history")
        # Fill action history beyond maxlen
        for i in range(60):
            model.record_action(f"action_{i}")

        data = model.to_dict()
        restored = AgentModel.from_dict(data)

        # Deque should have maxlen=50
        assert len(restored.action_history) == 50
        # Should contain last 50 items
        assert list(restored.action_history) == [f"action_{i}" for i in range(10, 60)]


class TestMindStateSerialization:
    """Test MindState.export_state() / import_state() round-trip."""

    def test_basic_roundtrip(self):
        """Test export and import of MindState."""
        mind = MindState(owner_id="agent_owner")

        # Add some models
        model1 = mind.get_or_create("agent_1")
        model1.estimated_disposition = 0.8
        model1.record_action("gather")
        model1.times_helped_me = 5

        model2 = mind.get_or_create("agent_2")
        model2.estimated_disposition = -0.3
        model2.record_action("attack")
        model2.times_attacked_me = 2

        # Export
        exported = mind.export_state()

        assert exported["owner_id"] == "agent_owner"
        assert "agent_1" in exported["models"]
        assert "agent_2" in exported["models"]

        # Import into new MindState
        restored_mind = MindState(owner_id="agent_owner")
        restored_mind.import_state(exported)

        # Verify models restored
        assert len(restored_mind.models) == 2
        assert "agent_1" in restored_mind.models
        assert "agent_2" in restored_mind.models

        restored_model1 = restored_mind.get("agent_1")
        assert restored_model1 is not None
        assert restored_model1.estimated_disposition == 0.8
        assert restored_model1.times_helped_me == 5

        restored_model2 = restored_mind.get("agent_2")
        assert restored_model2 is not None
        assert restored_model2.estimated_disposition == -0.3
        assert restored_model2.times_attacked_me == 2

    def test_empty_mind_state(self):
        """Test export/import of empty MindState."""
        mind = MindState(owner_id="agent_empty")

        exported = mind.export_state()
        assert exported["owner_id"] == "agent_empty"
        assert exported["models"] == {}

        restored = MindState(owner_id="agent_empty")
        restored.import_state(exported)
        assert len(restored.models) == 0


class TestEffectivenessEnginePersistence:
    """Test that effectiveness engine now persists fitness snapshots and pending predictions."""

    def test_export_includes_fitness_snapshots(self):
        """Test that export_state includes fitness_snapshots."""
        engine = EffectivenessEngine()

        # Add some fitness snapshots
        engine._fitness_snapshots["agent_1"] = [(10, 0.5), (20, 0.6), (30, 0.7)]
        engine._fitness_snapshots["agent_2"] = [(15, 0.4), (25, 0.5)]

        exported = engine.export_state()

        assert "fitness_snapshots" in exported
        assert "agent_1" in exported["fitness_snapshots"]
        assert exported["fitness_snapshots"]["agent_1"] == [(10, 0.5), (20, 0.6), (30, 0.7)]
        assert exported["fitness_snapshots"]["agent_2"] == [(15, 0.4), (25, 0.5)]

    def test_export_includes_pending_predictions(self):
        """Test that export_state includes pending_predictions."""
        engine = EffectivenessEngine()

        # Add pending predictions
        engine._pending_predictions["agent_1"] = (100, 0.7, 0.3)
        engine._pending_predictions["agent_2"] = (105, 0.2, 0.8)

        exported = engine.export_state()

        assert "pending_predictions" in exported
        assert "agent_1" in exported["pending_predictions"]
        assert exported["pending_predictions"]["agent_1"] == [100, 0.7, 0.3]
        assert exported["pending_predictions"]["agent_2"] == [105, 0.2, 0.8]

    def test_import_restores_fitness_snapshots(self):
        """Test that import_state restores fitness_snapshots."""
        engine = EffectivenessEngine()

        data = {
            "nudge_scores": [],
            "router_records": [],
            "classifier_records": [],
            "quality_scores": {},
            "classifier_accuracy": {},
            "fitness_snapshots": {
                "agent_1": [[10, 0.5], [20, 0.6]],
                "agent_2": [[15, 0.4]],
            },
            "pending_predictions": {},
        }

        engine.import_state(data)

        assert "agent_1" in engine._fitness_snapshots
        assert engine._fitness_snapshots["agent_1"] == [(10, 0.5), (20, 0.6)]
        assert engine._fitness_snapshots["agent_2"] == [(15, 0.4)]

    def test_import_restores_pending_predictions(self):
        """Test that import_state restores pending_predictions."""
        engine = EffectivenessEngine()

        data = {
            "nudge_scores": [],
            "router_records": [],
            "classifier_records": [],
            "quality_scores": {},
            "classifier_accuracy": {},
            "fitness_snapshots": {},
            "pending_predictions": {
                "agent_1": [100, 0.7, 0.3],
                "agent_2": [105, 0.2, 0.8],
            },
        }

        engine.import_state(data)

        assert "agent_1" in engine._pending_predictions
        assert engine._pending_predictions["agent_1"] == (100, 0.7, 0.3)
        assert engine._pending_predictions["agent_2"] == (105, 0.2, 0.8)

    def test_backward_compat_missing_fields(self):
        """Test that import_state handles old checkpoints without new fields."""
        engine = EffectivenessEngine()

        # Old checkpoint data (no fitness_snapshots or pending_predictions)
        data = {
            "nudge_scores": [],
            "router_records": [],
            "classifier_records": [],
            "quality_scores": {},
            "classifier_accuracy": {},
        }

        # Should not raise error
        engine.import_state(data)

        # Should have empty dicts for new fields
        assert engine._fitness_snapshots == {}
        assert engine._pending_predictions == {}

    def test_roundtrip(self):
        """Test full export/import round-trip."""
        engine = EffectivenessEngine()

        # Populate data
        engine._fitness_snapshots["agent_1"] = [(10, 0.5), (20, 0.6)]
        engine._pending_predictions["agent_1"] = (100, 0.7, 0.3)
        engine._quality_scores["reactive"] = 0.8

        # Export
        exported = engine.export_state()

        # Import into new engine
        restored = EffectivenessEngine()
        restored.import_state(exported)

        # Verify
        assert restored._fitness_snapshots == engine._fitness_snapshots
        assert restored._pending_predictions == engine._pending_predictions
        assert restored._quality_scores == engine._quality_scores


class TestTrajectorySchemaExtensions:
    """Test that AgentSnapshot has the new effectiveness and metacog fields."""

    def test_agent_snapshot_has_effectiveness_fields(self):
        """Test that AgentSnapshot includes effectiveness fields."""
        snapshot = AgentSnapshot(
            tick=10,
            agent_id="agent_1",
            agent_name="TestAgent",
            archetype="survivalist",
            position=(5, 7),
            alive=True,
            hunger=80.0,
            thirst=70.0,
            energy=60.0,
            health=90.0,
            traits={},
            sensation_summary={},
            reflection={},
            intention={},
            action_type="gather",
            action_target="food",
            action_target_agent=None,
            action_succeeded=True,
            needs_delta={},
            inventory={},
            effectiveness_classifier_accuracy=0.75,
            effectiveness_router_quality={"reactive": 0.8, "social": 0.6},
            metacog_fok_confidence=0.65,
        )

        # Verify fields exist and have expected values
        assert snapshot.effectiveness_classifier_accuracy == 0.75
        assert snapshot.effectiveness_router_quality == {"reactive": 0.8, "social": 0.6}
        assert snapshot.metacog_fok_confidence == 0.65

    def test_agent_snapshot_default_values(self):
        """Test that new fields have sensible defaults."""
        snapshot = AgentSnapshot(
            tick=10,
            agent_id="agent_1",
            agent_name="TestAgent",
            archetype="survivalist",
            position=(5, 7),
            alive=True,
            hunger=80.0,
            thirst=70.0,
            energy=60.0,
            health=90.0,
            traits={},
            sensation_summary={},
            reflection={},
            intention={},
            action_type="gather",
            action_target="food",
            action_target_agent=None,
            action_succeeded=True,
            needs_delta={},
            inventory={},
        )

        # Defaults should be set
        assert snapshot.effectiveness_classifier_accuracy == 0.5
        assert snapshot.effectiveness_router_quality == {}
        assert snapshot.metacog_fok_confidence == 0.5

    def test_agent_snapshot_to_dict_includes_new_fields(self):
        """Test that to_dict() includes the new fields."""
        snapshot = AgentSnapshot(
            tick=10,
            agent_id="agent_1",
            agent_name="TestAgent",
            archetype="survivalist",
            position=(5, 7),
            alive=True,
            hunger=80.0,
            thirst=70.0,
            energy=60.0,
            health=90.0,
            traits={},
            sensation_summary={},
            reflection={},
            intention={},
            action_type="gather",
            action_target="food",
            action_target_agent=None,
            action_succeeded=True,
            needs_delta={},
            inventory={},
            effectiveness_classifier_accuracy=0.85,
            effectiveness_router_quality={"dual_process": 0.9},
            metacog_fok_confidence=0.72,
        )

        snapshot_dict = snapshot.to_dict()

        assert "effectiveness_classifier_accuracy" in snapshot_dict
        assert "effectiveness_router_quality" in snapshot_dict
        assert "metacog_fok_confidence" in snapshot_dict
        assert snapshot_dict["effectiveness_classifier_accuracy"] == 0.85
        assert snapshot_dict["effectiveness_router_quality"] == {"dual_process": 0.9}
        assert snapshot_dict["metacog_fok_confidence"] == 0.72
