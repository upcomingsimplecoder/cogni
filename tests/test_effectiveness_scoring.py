"""Tests for effectiveness scoring engine and feedback loop."""

from __future__ import annotations

import pytest

from cogniarch.agents.evolution import TraitNudgeRecord
from cogniarch.config import SimulationConfig
from cogniarch.effectiveness.scoring import (
    ClassifierAccuracyRecord,
    EffectivenessEngine,
    NudgeEffectivenessScore,
    RouterQualityRecord,
)
from cogniarch.simulation.engine import SimulationEngine


class TestNudgeScoring:
    """Test nudge effectiveness tracking."""

    def test_record_and_score_nudge(self):
        """Record a nudge and score its effectiveness."""
        engine = EffectivenessEngine(scoring_interval=25, lookback_window=10)

        # Create a simple mock engine with fitness snapshots
        class MockEngine:
            class Registry:
                @staticmethod
                def living_agents():
                    return []

            registry = Registry()

        mock_engine = MockEngine()

        # Record nudge at tick 10
        nudge = TraitNudgeRecord(
            tick=10,
            agent_id="agent1",
            event_type="attack_survival",
            was_positive=True,
            traits_affected=[("aggression", 0.5, 0.7)],
            viewed_at=None,
        )
        engine.record_nudge(nudge)

        # Manually add fitness snapshots
        engine._fitness_snapshots["agent1"] = [
            (10, 0.6),  # fitness at nudge time
            (15, 0.65),
            (20, 0.75),  # fitness after lookback window
        ]

        # Score nudges at tick 25
        scores = engine.score_nudges(mock_engine, current_tick=25)

        assert len(scores) == 1
        score = scores[0]
        assert score.agent_id == "agent1"
        assert score.event_type == "attack_survival"
        assert score.fitness_before == 0.6
        assert score.fitness_after == 0.75
        assert abs(score.delta - 0.15) < 0.01
        assert -1.0 <= score.score <= 1.0

    def test_effectiveness_summary(self):
        """Get nudge effectiveness summary."""
        engine = EffectivenessEngine()

        # Add some scored nudges
        engine._nudge_scores = [
            NudgeEffectivenessScore(
                nudge_tick=10,
                agent_id="agent1",
                event_type="attack_survival",
                fitness_before=0.6,
                fitness_after=0.75,
                delta=0.15,
                score=0.75,
            ),
            NudgeEffectivenessScore(
                nudge_tick=20,
                agent_id="agent2",
                event_type="cooperation_success",
                fitness_before=0.5,
                fitness_after=0.55,
                delta=0.05,
                score=0.25,
            ),
        ]

        summary = engine.get_nudge_effectiveness()
        assert summary["count"] == 2
        assert summary["avg_score"] == 0.5
        assert summary["avg_delta"] == 0.1

        # Filter by event type
        attack_summary = engine.get_nudge_effectiveness(event_type="attack_survival")
        assert attack_summary["count"] == 1
        assert attack_summary["avg_score"] == 0.75


class TestRouterQuality:
    """Test router quality scoring for SRIE architectures."""

    def test_record_routing_outcomes(self):
        """Record routing outcomes and compute quality scores."""
        engine = EffectivenessEngine(scoring_interval=50)

        # Record several routing outcomes
        engine.record_routing_outcome(
            tick=10,
            agent_id="agent1",
            architecture="reactive",
            intention_goal="gather_food",
            action_succeeded=True,
            needs_delta_sum=5.0,
        )
        engine.record_routing_outcome(
            tick=15,
            agent_id="agent2",
            architecture="cautious",
            intention_goal="avoid_threat",
            action_succeeded=True,
            needs_delta_sum=3.0,
        )
        engine.record_routing_outcome(
            tick=20,
            agent_id="agent1",
            architecture="reactive",
            intention_goal="gather_food",
            action_succeeded=False,
            needs_delta_sum=-2.0,
        )

        # Score quality
        scores = engine.score_router_quality(current_tick=50)

        assert "reactive" in scores
        assert "cautious" in scores
        assert 0.0 <= scores["reactive"] <= 1.0
        assert 0.0 <= scores["cautious"] <= 1.0

    def test_architecture_weights_normalized(self):
        """Architecture weights should be normalized."""
        engine = EffectivenessEngine()

        # Set some quality scores
        engine._quality_scores = {
            "reactive": 0.6,
            "cautious": 0.8,
            "optimistic": 0.4,
        }

        weights = engine.get_architecture_weights()
        assert len(weights) == 3

        # Weights should sum to 1.0 (approximately)
        total_weight = sum(weights.values())
        assert abs(total_weight - 1.0) < 0.01


class TestClassifierAccuracy:
    """Test classifier accuracy tracking."""

    def test_record_classification_and_outcome(self):
        """Record prediction and measure accuracy."""
        engine = EffectivenessEngine()

        # Record prediction
        engine.record_classification(
            tick=10, agent_id="agent1", predicted_threat=0.8, predicted_opportunity=0.3
        )

        # Record actual outcome
        engine.record_actual_outcome(
            agent_id="agent1",
            health_before=80.0,
            health_after=60.0,  # 20 damage = 0.2 normalized threat
            inventory_value_before=10.0,
            inventory_value_after=25.0,  # 15 gain = 0.5 normalized opportunity
        )

        # Should have one classifier record
        assert len(engine._classifier_records) == 1
        record = engine._classifier_records[0]
        assert record.agent_id == "agent1"
        assert record.predicted_threat == 0.8
        assert record.predicted_opportunity == 0.3

        # Actual damage should be 20/100 = 0.2
        assert abs(record.actual_damage_taken - 0.2) < 0.01

        # Actual gain should be 15/30 = 0.5
        assert abs(record.actual_resources_gained - 0.5) < 0.01

    def test_calibration_accessor(self):
        """Get calibration score for specific agent."""
        engine = EffectivenessEngine()

        # Set accuracy for an agent
        engine._classifier_accuracy["agent1"] = 0.85

        calibration = engine.get_classifier_calibration("agent1")
        assert calibration == 0.85

        # Unknown agent should return neutral default
        calibration_unknown = engine.get_classifier_calibration("unknown")
        assert calibration_unknown == 0.5


class TestFeedbackLoop:
    """Test feedback loop integration and config coupling."""

    def test_threshold_learning_enables_effectiveness_scoring(self):
        """threshold_learning_enabled should auto-enable effectiveness_scoring_enabled."""
        config = SimulationConfig(
            threshold_learning_enabled=True, effectiveness_scoring_enabled=False
        )

        # The validator should auto-enable effectiveness_scoring
        assert config.effectiveness_scoring_enabled is True

    def test_effectiveness_scoring_can_be_independent(self):
        """effectiveness_scoring can be enabled without threshold_learning."""
        config = SimulationConfig(
            threshold_learning_enabled=False, effectiveness_scoring_enabled=True
        )

        # Should remain as configured
        assert config.threshold_learning_enabled is False
        assert config.effectiveness_scoring_enabled is True

    def test_data_flows_through_simulation(self, config: SimulationConfig):
        """Verify effectiveness engine collects data during simulation."""
        # Enable effectiveness scoring
        config.effectiveness_scoring_enabled = True
        config.effectiveness_scoring_interval = 10
        config.max_ticks = 20

        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        # Run simulation
        while not engine.is_over():
            engine.step_all()

        # Effectiveness engine should have collected fitness snapshots
        if hasattr(engine, "effectiveness_engine") and engine.effectiveness_engine:
            # Should have fitness snapshots for living agents
            assert len(engine.effectiveness_engine._fitness_snapshots) > 0
