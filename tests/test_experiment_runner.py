"""Tests for experiment runner with auto-analyze and auto-push features."""

from __future__ import annotations

from unittest.mock import MagicMock, Mock, patch

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.experiments.config import ExperimentCondition, ExperimentConfig
from cogniarch.experiments.runner import ExperimentRunner


class TestBasicExecution:
    """Test basic experiment execution."""

    def test_run_all_returns_results(self):
        """run_all should return list of RunResult objects."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[
                ExperimentCondition(name="control", overrides={}),
            ],
            replicates=2,
        )

        runner = ExperimentRunner(config)
        results = runner.run_all()

        assert len(results) == 2  # 1 condition × 2 replicates
        assert all(r.condition_name == "control" for r in results)
        assert results[0].replicate == 0
        assert results[1].replicate == 1

    def test_metrics_collected(self):
        """Metrics should be collected from simulation."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            metrics=["agents_alive_at_end", "avg_survival_ticks"],
        )

        runner = ExperimentRunner(config)
        results = runner.run_all()

        assert len(results) == 1
        result = results[0]
        assert "agents_alive_at_end" in result.metrics
        assert "avg_survival_ticks" in result.metrics
        assert isinstance(result.metrics["agents_alive_at_end"], float)

    def test_trajectory_recorded(self):
        """Trajectories should be recorded when enabled."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            record_trajectories=True,
        )

        runner = ExperimentRunner(config)
        results = runner.run_all()

        assert len(results) == 1
        result = results[0]
        assert result.trajectory_path is not None


class TestAutoAnalyze:
    """Test auto-analyze feature."""

    def test_auto_analyze_runs_behavioral_analyzer(self):
        """Auto-analyze should run BehavioralAnalyzer when enabled."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            record_trajectories=True,
            auto_analyze=True,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.analysis.behavioral.BehavioralAnalyzer") as mock_analyzer_class:
            mock_analyzer = MagicMock()
            mock_analyzer_class.return_value = mock_analyzer
            mock_analyzer.behavioral_fingerprint.return_value = {
                "action_distribution": {"move": 0.5},
                "social_ratio": 0.2,
            }

            with patch("cogniarch.trajectory.loader.TrajectoryLoader") as mock_loader:
                mock_dataset = MagicMock()
                mock_dataset.agent_snapshots = []
                mock_loader.from_jsonl.return_value = mock_dataset

                results = runner.run_all()

                # Analyzer should have been instantiated
                assert mock_analyzer_class.called

    def test_auto_analyze_disabled_by_default(self):
        """Auto-analyze should not run when disabled."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            record_trajectories=True,
            auto_analyze=False,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.analysis.behavioral.BehavioralAnalyzer") as mock_analyzer_class:
            results = runner.run_all()

            # Analyzer should NOT have been called
            assert not mock_analyzer_class.called

    def test_auto_analyze_handles_errors_gracefully(self):
        """Auto-analyze should not crash experiment if it fails."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            record_trajectories=True,
            auto_analyze=True,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.analysis.behavioral.BehavioralAnalyzer") as mock_analyzer_class:
            mock_analyzer_class.side_effect = Exception("Analysis failed")

            # Should not raise, just log and continue
            results = runner.run_all()
            assert len(results) == 1


class TestAutoPush:
    """Test auto-push to HuggingFace feature."""

    def test_auto_push_calls_publisher(self):
        """Auto-push should call HuggingFacePublisher when enabled."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            auto_push_hf=True,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.experiments.hf_push.HuggingFacePublisher") as mock_publisher_class:
            mock_publisher = MagicMock()
            mock_publisher_class.return_value = mock_publisher
            mock_publisher.push_benchmark.return_value = "https://hf.co/dataset"

            results = runner.run_all()

            # Publisher should have been called
            assert mock_publisher_class.called
            assert mock_publisher.push_benchmark.called

    def test_auto_push_disabled_by_default(self):
        """Auto-push should not run when disabled."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            auto_push_hf=False,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.experiments.hf_push.HuggingFacePublisher") as mock_publisher_class:
            results = runner.run_all()

            # Publisher should NOT have been called
            assert not mock_publisher_class.called

    def test_auto_push_handles_import_error(self):
        """Auto-push should handle missing HuggingFace hub gracefully."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            auto_push_hf=True,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.experiments.hf_push.HuggingFacePublisher") as mock_publisher_class:
            mock_publisher_class.side_effect = ImportError("huggingface_hub not installed")

            # Should not raise, just log and continue
            results = runner.run_all()
            assert len(results) == 1

    def test_auto_push_handles_runtime_errors(self):
        """Auto-push should handle runtime errors gracefully."""
        config = ExperimentConfig(
            name="test_exp",
            description="Test experiment",
            base={"max_ticks": 10, "num_agents": 2},
            conditions=[ExperimentCondition(name="control", overrides={})],
            replicates=1,
            auto_push_hf=True,
        )

        runner = ExperimentRunner(config)

        with patch("cogniarch.experiments.hf_push.HuggingFacePublisher") as mock_publisher_class:
            mock_publisher = MagicMock()
            mock_publisher_class.return_value = mock_publisher
            mock_publisher.push_benchmark.side_effect = RuntimeError("HF auth failed")

            # Should not raise, just log and continue
            results = runner.run_all()
            assert len(results) == 1
