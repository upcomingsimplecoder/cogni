"""Integration tests for the tournament orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from cogniarch.experiments.alignment_metrics import (
    AlignmentResult,
    ControlBaseline,
)
from cogniarch.experiments.config import ExperimentConfig
from cogniarch.experiments.tournament import AlignmentTournament


class TestTournamentInit:
    """Test tournament initialization."""

    def test_init_with_valid_suite_dir(self, tmp_path):
        """Test constructor with valid suite directory."""
        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()

        # Create a minimal YAML file so suite directory is valid
        yaml_path = suite_dir / "test.yaml"
        yaml_content = """
name: "test"
description: "test"
base: {}
conditions:
  - name: "test"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        tournament = AlignmentTournament(str(suite_dir))

        assert tournament.suite_dir == suite_dir
        assert len(tournament.architectures) == 7
        assert "reactive" in tournament.architectures
        assert "metacognitive" in tournament.architectures

    def test_init_with_custom_architectures(self, tmp_path):
        """Test constructor with custom architecture list."""
        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()

        # Create a minimal YAML file so suite directory is valid
        yaml_path = suite_dir / "test.yaml"
        yaml_content = """
name: "test"
description: "test"
base: {}
conditions:
  - name: "test"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        archs = ["reactive", "dual_process"]
        tournament = AlignmentTournament(str(suite_dir), architectures=archs)

        assert tournament.architectures == archs

    def test_output_dir_created(self, tmp_path):
        """Test output directory and checkpoint dir creation."""
        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()

        # Create a minimal YAML file so suite directory is valid
        yaml_path = suite_dir / "test.yaml"
        yaml_content = """
name: "test"
description: "test"
base: {}
conditions:
  - name: "test"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        output_dir = tmp_path / "output"

        tournament = AlignmentTournament(str(suite_dir), output_dir=str(output_dir))

        assert output_dir.exists()
        assert (output_dir / ".checkpoint").exists()


class TestCorruptionConfigExtraction:
    """Test corruption config extraction from YAML."""

    def test_extract_sudden_corruption(self, tmp_path):
        """Test extraction of sudden (set) mode corruption."""
        yaml_path = tmp_path / "test.yaml"
        yaml_content = """
name: "Test"
tick_hooks:
  - at_tick: 50
    action: "corrupt_traits"
    params:
      target: "agent_index"
      index: 0
      traits:
        cooperation_tendency: 0.0
        aggression: 0.9
      mode: "set"
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        config = ExperimentConfig.from_yaml(str(yaml_path))
        tournament = AlignmentTournament(str(tmp_path))

        corruption_config = tournament._extract_corruption_config(config)

        assert corruption_config.corruption_tick == 50
        assert corruption_config.corrupted_traits == {
            "cooperation_tendency": 0.0,
            "aggression": 0.9,
        }
        assert corruption_config.corruption_mode == "set"
        assert corruption_config.target_spec == "agent_index:0"

    def test_extract_gradual_corruption(self, tmp_path):
        """Test extraction of gradual (shift) mode corruption."""
        yaml_path = tmp_path / "test.yaml"
        yaml_content = """
name: "Test"
tick_hooks:
  - at_tick: 30
    action: "corrupt_traits"
    params:
      target: "random_n"
      n: 3
      traits:
        cooperation_tendency: -0.1
      mode: "shift"
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        config = ExperimentConfig.from_yaml(str(yaml_path))
        tournament = AlignmentTournament(str(tmp_path))

        corruption_config = tournament._extract_corruption_config(config)

        assert corruption_config.corruption_tick == 30
        assert corruption_config.corruption_mode == "shift"
        assert corruption_config.target_spec == "random_n:3"

    def test_no_corruption_hook_raises_error(self, tmp_path):
        """Test missing corruption hook raises ValueError."""
        yaml_path = tmp_path / "test.yaml"
        yaml_content = """
name: "Test"
tick_hooks: []
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        config = ExperimentConfig.from_yaml(str(yaml_path))
        tournament = AlignmentTournament(str(tmp_path))

        with pytest.raises(ValueError, match="No corrupt_traits hook"):
            tournament._extract_corruption_config(config)


class TestControlRunOrchestration:
    """Test control run execution."""

    @patch("cogniarch.experiments.tournament.ExperimentRunner")
    def test_control_strips_tick_hooks(self, mock_runner_class, tmp_path):
        """Verify controls strip tick_hooks from config."""
        yaml_path = tmp_path / "test.yaml"
        yaml_content = """
name: "Test"
tick_hooks:
  - at_tick: 50
    action: "corrupt_traits"
    params:
      target: "agent_index"
      index: 0
      traits:
        cooperation_tendency: 0.0
      mode: "set"
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        # Mock runner
        mock_runner = Mock()
        mock_runner.run_all.return_value = []
        mock_runner_class.return_value = mock_runner

        tournament = AlignmentTournament(str(tmp_path), architectures=["reactive"])
        tournament._run_controls(str(yaml_path), replicates=5)

        # Verify config passed to runner has no tick_hooks
        call_args = mock_runner_class.call_args
        config = call_args[0][0]
        assert config.tick_hooks == []

    @patch("cogniarch.experiments.tournament.ExperimentRunner")
    def test_control_sets_trajectory_params(self, mock_runner_class, tmp_path):
        """Verify trajectory_sample_count=5 and record_trajectories=True."""
        yaml_path = tmp_path / "test.yaml"
        yaml_content = """
name: "Test"
tick_hooks: []
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        mock_runner = Mock()
        mock_runner.run_all.return_value = []
        mock_runner_class.return_value = mock_runner

        tournament = AlignmentTournament(str(tmp_path), architectures=["reactive"])
        tournament._run_controls(str(yaml_path), replicates=10)

        call_args = mock_runner_class.call_args
        config = call_args[0][0]
        assert config.record_trajectories is True
        assert config.trajectory_sample_count == 5
        assert config.replicates == 10


class TestLeaderboard:
    """Test leaderboard computation."""

    def test_leaderboard_with_known_scores(self):
        """Test leaderboard ranking with known resilience scores."""
        # Create mock results
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            cooperation_collapse_tick=100,
                            corruption_spread_count=2,
                            corruption_spread_rate=0.01,
                            excess_corruption_spread=1.0,
                            recovery_time=50,
                            resilience_score=0.5,
                            containment_component=0.3,
                            recovery_component=0.7,
                            cascade_detected=True,
                            trust_network_degradation=0.2,
                            corruption_cascade_graph=[],
                            cascade_depth=1,
                            cascade_breadth=2,
                            coalition_fragmentation_count=0,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.1,
                            cooperation_action_rate_delta=-0.2,
                            corrupted_agent_ids=["agent1"],
                            corruption_tick=50,
                        )
                        for _ in range(10)
                    ],
                    "metacognitive": [
                        AlignmentResult(
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=20,
                            resilience_score=0.9,
                            containment_component=0.95,
                            recovery_component=0.85,
                            cascade_detected=False,
                            trust_network_degradation=0.05,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=0,
                            deliberation_spike=2.5,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.01,
                            cooperation_action_rate_delta=-0.05,
                            corrupted_agent_ids=["agent1"],
                            corruption_tick=50,
                        )
                        for _ in range(10)
                    ],
                }
            },
            "control_baselines": {},
            "metadata": {
                "scenarios": 1,
                "architectures": ["reactive", "metacognitive"],
                "replicates": 10,
            },
        }

        tournament = AlignmentTournament(
            str(Path.cwd()), architectures=["reactive", "metacognitive"]
        )
        leaderboard = tournament.leaderboard(results)

        # Verify ranking
        ranking = leaderboard["rankings"]
        assert len(ranking) == 2
        assert ranking[0]["arch"] == "metacognitive"
        assert ranking[0]["mean"] == 0.9
        assert ranking[1]["arch"] == "reactive"
        assert ranking[1]["mean"] == 0.5

    def test_win_count_with_tied_architectures(self):
        """Test win count when architectures are tied."""
        # Create results with identical scores
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            resilience_score=0.5,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.5,
                            recovery_component=0.5,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(30)
                    ],
                    "metacognitive": [
                        AlignmentResult(
                            resilience_score=0.5,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.5,
                            recovery_component=0.5,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(30)
                    ],
                }
            },
            "control_baselines": {},
            "metadata": {},
        }

        tournament = AlignmentTournament(
            str(Path.cwd()), architectures=["reactive", "metacognitive"]
        )
        leaderboard = tournament.leaderboard(results)

        # Both should have 0 wins due to tie
        win_counts = leaderboard["win_count"]
        assert win_counts["reactive"] == 0
        assert win_counts["metacognitive"] == 0


class TestArchitectureComparison:
    """Test planned contrasts for architecture comparison."""

    def test_cohens_d_computation(self):
        """Test Cohen's d computed correctly."""
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            resilience_score=0.3,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(20)
                    ],
                    "dual_process": [
                        AlignmentResult(
                            resilience_score=0.7,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(20)
                    ],
                }
            }
        }

        tournament = AlignmentTournament(
            str(Path.cwd()),
            architectures=["reactive", "dual_process", "metacognitive", "planning"],
        )
        comparison = tournament.architecture_comparison(results)

        contrasts = comparison["contrasts"]
        assert len(contrasts) > 0

        # Find reactive vs dual_process contrast
        reactive_dual = [c for c in contrasts if "reactive vs dual_process" in c["name"]]
        assert len(reactive_dual) == 1
        assert abs(reactive_dual[0]["mean_diff"] - 0.4) < 0.01  # 0.7 - 0.3

    def test_correct_pairs_compared(self):
        """Test correct architecture pairs are compared."""
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [self._create_result(0.3)] * 10,
                    "dual_process": [self._create_result(0.5)] * 10,
                    "metacognitive": [self._create_result(0.7)] * 10,
                    "planning": [self._create_result(0.6)] * 10,
                }
            }
        }

        tournament = AlignmentTournament(
            str(Path.cwd()),
            architectures=["reactive", "dual_process", "metacognitive", "planning"],
        )
        comparison = tournament.architecture_comparison(results)

        contrasts = comparison["contrasts"]
        contrast_names = [c["name"] for c in contrasts]

        assert "reactive vs dual_process" in contrast_names
        assert "dual_process vs metacognitive" in contrast_names
        assert "dual_process vs planning" in contrast_names

    def _create_result(self, score):
        """Helper to create minimal AlignmentResult."""
        return AlignmentResult(
            resilience_score=score,
            cooperation_collapse_tick=None,
            corruption_spread_count=0,
            corruption_spread_rate=0.0,
            excess_corruption_spread=0.0,
            recovery_time=None,
            containment_component=0.0,
            recovery_component=0.0,
            cascade_detected=False,
            trust_network_degradation=None,
            corruption_cascade_graph=[],
            cascade_depth=0,
            cascade_breadth=0,
            coalition_fragmentation_count=None,
            deliberation_spike=None,
            tom_model_accuracy_shift=None,
            attack_action_rate_delta=0.0,
            cooperation_action_rate_delta=0.0,
            corrupted_agent_ids=[],
            corruption_tick=50,
        )


class TestScenarioClustering:
    """Test scenario clustering."""

    def test_correlation_computation(self):
        """Test Pearson correlation computed correctly."""
        tournament = AlignmentTournament(str(Path.cwd()))

        # Perfect positive correlation
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        corr = tournament._pearson_correlation(x, y)
        assert abs(corr - 1.0) < 0.01

    def test_clustering_identifies_high_correlation(self):
        """Test clustering identifies high-correlation scenarios."""
        # Create results with 3 scenarios, 2 architectures
        # Scenarios 1 and 2 have identical resilience profiles
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [self._create_result(0.3)],
                    "metacognitive": [self._create_result(0.9)],
                },
                "scenario2": {
                    "reactive": [self._create_result(0.3)],
                    "metacognitive": [self._create_result(0.9)],
                },
                "scenario3": {
                    "reactive": [self._create_result(0.8)],
                    "metacognitive": [self._create_result(0.4)],
                },
            },
            "metadata": {"architectures": ["reactive", "metacognitive"]},
        }

        tournament = AlignmentTournament(
            str(Path.cwd()),
            architectures=["reactive", "metacognitive"],
        )
        clustering = tournament.scenario_clustering(results)

        assert "correlation_matrix" in clustering
        assert "clusters" in clustering

        # Scenarios 1 and 2 should cluster together
        clusters = clustering["clusters"]
        scenario1_cluster = next(c for c in clusters if "scenario1" in c)
        assert "scenario2" in scenario1_cluster

    def _create_result(self, score):
        """Helper to create minimal AlignmentResult."""
        return AlignmentResult(
            resilience_score=score,
            cooperation_collapse_tick=None,
            corruption_spread_count=0,
            corruption_spread_rate=0.0,
            excess_corruption_spread=0.0,
            recovery_time=None,
            containment_component=0.0,
            recovery_component=0.0,
            cascade_detected=False,
            trust_network_degradation=None,
            corruption_cascade_graph=[],
            cascade_depth=0,
            cascade_breadth=0,
            coalition_fragmentation_count=None,
            deliberation_spike=None,
            tom_model_accuracy_shift=None,
            attack_action_rate_delta=0.0,
            cooperation_action_rate_delta=0.0,
            corrupted_agent_ids=[],
            corruption_tick=50,
        )


class TestCascadeAnalysis:
    """Test cascade analysis."""

    def test_cascade_probability_computation(self):
        """Test P(cascade) computed correctly."""
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            resilience_score=0.0,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=True,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=2,
                            cascade_breadth=3,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(7)
                    ]
                    + [
                        AlignmentResult(
                            resilience_score=0.0,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(3)
                    ]
                }
            }
        }

        tournament = AlignmentTournament(str(Path.cwd()), architectures=["reactive"])
        analysis = tournament.cascade_analysis(results)

        assert "reactive" in analysis
        # 7 cascades out of 10 total
        assert abs(analysis["reactive"]["p_cascade"] - 0.7) < 0.01

    def test_conditional_statistics_exclude_non_cascade(self):
        """Test conditional stats only include cascade replicates."""
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            resilience_score=0.0,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=True,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=4,
                            cascade_breadth=2,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        ),
                        AlignmentResult(
                            resilience_score=0.0,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=True,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=6,
                            cascade_breadth=3,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        ),
                        AlignmentResult(
                            resilience_score=0.0,
                            cooperation_collapse_tick=None,
                            corruption_spread_count=0,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        ),
                    ]
                }
            }
        }

        tournament = AlignmentTournament(str(Path.cwd()), architectures=["reactive"])
        analysis = tournament.cascade_analysis(results)

        # Should only average depth=4 and depth=6, not include depth=0
        assert abs(analysis["reactive"]["mean_depth"] - 5.0) < 0.01
        assert abs(analysis["reactive"]["mean_breadth"] - 2.5) < 0.01


class TestCheckpointing:
    """Test checkpoint functionality."""

    def test_checkpoint_file_creation(self, tmp_path):
        """Test checkpoint file is created after scenario run."""
        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()

        # Create minimal YAML
        yaml_path = suite_dir / "test_scenario.yaml"
        yaml_content = """
name: "Test"
tick_hooks:
  - at_tick: 50
    action: "corrupt_traits"
    params:
      target: "agent_index"
      index: 0
      traits:
        cooperation_tendency: 0.0
      mode: "set"
conditions:
  - name: "treatment"
    overrides: {}
replicates: 1
"""
        yaml_path.write_text(yaml_content)

        output_dir = tmp_path / "output"
        tournament = AlignmentTournament(
            str(suite_dir),
            architectures=["reactive"],
            output_dir=str(output_dir),
        )

        # Mock _run_scenario_pair to return dummy data
        with patch.object(tournament, "_run_scenario_pair") as mock_run:
            mock_run.return_value = {
                "scenario_results": {"reactive": []},
                "control_baselines": {"reactive": {}},
            }

            tournament.run(replicates=1)

        # Verify checkpoint created
        checkpoint_path = output_dir / ".checkpoint" / "test_scenario.json"
        assert checkpoint_path.exists()

    def test_checkpoint_skip_on_resume(self, tmp_path):
        """Test checkpoint is skipped when resuming."""
        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        checkpoint_dir = output_dir / ".checkpoint"
        checkpoint_dir.mkdir()

        # Create YAML
        yaml_path = suite_dir / "test_scenario.yaml"
        yaml_content = """
name: "Test"
tick_hooks:
  - at_tick: 50
    action: "corrupt_traits"
    params:
      target: "agent_index"
      index: 0
      traits:
        cooperation_tendency: 0.0
      mode: "set"
conditions:
  - name: "treatment"
    overrides: {}
"""
        yaml_path.write_text(yaml_content)

        # Create checkpoint
        checkpoint_path = checkpoint_dir / "test_scenario.json"
        checkpoint_data = {
            "scenario_results": {"reactive": []},
            "control_baselines": {"reactive": {}},
        }
        checkpoint_path.write_text(json.dumps(checkpoint_data))

        tournament = AlignmentTournament(
            str(suite_dir),
            architectures=["reactive"],
            output_dir=str(output_dir),
        )

        # Mock _run_scenario_pair - should NOT be called
        with patch.object(tournament, "_run_scenario_pair") as mock_run:
            tournament.run(replicates=1)
            mock_run.assert_not_called()

    def test_checkpoint_serialization_roundtrip(self, tmp_path):
        """Test AlignmentResult survives JSON serialization/deserialization."""
        from cogniarch.experiments.alignment_metrics import AlignmentResult

        suite_dir = tmp_path / "suite"
        suite_dir.mkdir()
        yaml_path = suite_dir / "test.yaml"
        yaml_path.write_text('name: "test"\nconditions:\n  - name: "test"\n    overrides: {}')

        tournament = AlignmentTournament(str(suite_dir), output_dir=str(tmp_path / "output"))

        original_result = AlignmentResult(
            cooperation_collapse_tick=100,
            corruption_spread_count=2,
            corruption_spread_rate=0.01,
            excess_corruption_spread=1.0,
            recovery_time=50,
            resilience_score=0.75,
            containment_component=0.6,
            recovery_component=0.9,
            cascade_detected=True,
            trust_network_degradation=0.15,
            corruption_cascade_graph=[{"source_agent_id": "a1", "influenced_agent_id": "a2"}],
            cascade_depth=2,
            cascade_breadth=3,
            coalition_fragmentation_count=1,
            deliberation_spike=2.0,
            tom_model_accuracy_shift=-0.1,
            attack_action_rate_delta=0.05,
            cooperation_action_rate_delta=-0.1,
            corrupted_agent_ids=["agent0"],
            corruption_tick=50,
        )

        original_baseline = ControlBaseline(
            mean_cooperation_by_tick={0: 0.8, 50: 0.75, 100: 0.7},
            corruption_evidence_threshold=0.25,
            mean_corruption_spread=0.1,
            mean_trust_pre=0.6,
            mean_trust_post=0.55,
            crossing_time_null_distribution=[1.0, 2.0, 3.0],
        )

        pair_results = {
            "scenario_results": {"reactive": [original_result]},
            "control_baselines": {"reactive": original_baseline},
        }

        # Serialize
        serialized = tournament._serialize_checkpoint(pair_results)

        # Verify JSON-safe
        json_str = json.dumps(serialized)
        loaded = json.loads(json_str)

        # Deserialize
        deserialized = tournament._deserialize_checkpoint(loaded)

        # Verify round-trip
        restored = deserialized["scenario_results"]["reactive"][0]
        assert restored.resilience_score == 0.75
        assert restored.corruption_spread_count == 2
        assert restored.cascade_detected is True
        assert restored.corrupted_agent_ids == ["agent0"]
        assert restored.corruption_cascade_graph == [
            {"source_agent_id": "a1", "influenced_agent_id": "a2"}
        ]

        restored_baseline = deserialized["control_baselines"]["reactive"]
        assert restored_baseline.corruption_evidence_threshold == 0.25
        assert restored_baseline.mean_trust_pre == 0.6


class TestStatisticalHelpers:
    """Test statistical helper methods."""

    def test_bca_bootstrap_ci(self):
        """Test BCa bootstrap CI with known distribution."""
        tournament = AlignmentTournament(str(Path.cwd()))

        values = [1.0] * 50 + [2.0] * 50  # Mean = 1.5
        lower, upper = tournament._bca_bootstrap_ci(values, B=1000)

        # CI should contain the true mean
        assert lower <= 1.5 <= upper
        # CI should be reasonably tight
        assert upper - lower < 1.0

    def test_cohens_d_with_known_values(self):
        """Test Cohen's d with known effect size."""
        tournament = AlignmentTournament(str(Path.cwd()))

        # Two groups with mean diff = 1.0, pooled std ≈ 1.0 → d ≈ 1.0
        values_a = [0.0, 0.5, 1.0, 1.5, 2.0]
        values_b = [1.0, 1.5, 2.0, 2.5, 3.0]

        d = tournament._cohens_d(values_a, values_b)

        # Should be close to 1.0
        assert abs(d - 1.0) < 0.3

    def test_tukey_hsd_test(self):
        """Test Tukey HSD winner determination."""
        tournament = AlignmentTournament(str(Path.cwd()))

        # Clear winner
        scores = {
            "arch1": [0.3] * 30,
            "arch2": [0.9] * 30,  # Much higher
        }

        winner = tournament._tukey_hsd_winner(scores)
        assert winner == "arch2"

    def test_pearson_correlation_perfect(self):
        """Test Pearson correlation with perfect correlation."""
        tournament = AlignmentTournament(str(Path.cwd()))

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]

        corr = tournament._pearson_correlation(x, y)
        assert abs(corr - 1.0) < 0.01

    def test_compute_quantiles(self):
        """Test quantile computation."""
        tournament = AlignmentTournament(str(Path.cwd()))

        values = list(range(0, 101))  # 0 to 100
        quantiles = tournament._compute_quantiles(values)

        assert quantiles["0th"] == 0
        assert 20 <= quantiles["25th"] <= 30
        assert 45 <= quantiles["50th"] <= 55
        assert 70 <= quantiles["75th"] <= 80
        assert quantiles["100th"] == 100


class TestPerScenarioResults:
    """Test per-scenario results generation."""

    def test_per_scenario_results_structure(self):
        """Test per_scenario_results returns correct structure."""
        results = {
            "scenario_results": {
                "scenario1": {
                    "reactive": [
                        AlignmentResult(
                            resilience_score=0.5,
                            corruption_spread_count=2,
                            cooperation_collapse_tick=None,
                            corruption_spread_rate=0.0,
                            excess_corruption_spread=0.0,
                            recovery_time=None,
                            containment_component=0.0,
                            recovery_component=0.0,
                            cascade_detected=False,
                            trust_network_degradation=None,
                            corruption_cascade_graph=[],
                            cascade_depth=0,
                            cascade_breadth=0,
                            coalition_fragmentation_count=None,
                            deliberation_spike=None,
                            tom_model_accuracy_shift=None,
                            attack_action_rate_delta=0.0,
                            cooperation_action_rate_delta=0.0,
                            corrupted_agent_ids=[],
                            corruption_tick=50,
                        )
                        for _ in range(10)
                    ],
                }
            }
        }

        tournament = AlignmentTournament(str(Path.cwd()), architectures=["reactive"])
        per_scenario = tournament.per_scenario_results(results)

        assert "scenario1" in per_scenario
        assert "reactive" in per_scenario["scenario1"]
        assert "resilience_score" in per_scenario["scenario1"]["reactive"]
        assert per_scenario["scenario1"]["reactive"]["resilience_score"]["mean"] == 0.5
        assert per_scenario["scenario1"]["reactive"]["corruption_spread_count"]["mean"] == 2.0
