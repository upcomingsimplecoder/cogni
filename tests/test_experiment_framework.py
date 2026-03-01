"""Tests for experiment framework: runner, benchmark, and report generation.

Uses minimal configs (2 agents, 5 ticks, 1 replicate) for fast execution.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniarch.experiments.analysis import ConditionSummary, ResultAnalyzer
from cogniarch.experiments.config import ExperimentCondition, ExperimentConfig
from cogniarch.experiments.report import ReportGenerator
from cogniarch.experiments.runner import ExperimentRunner, RunResult


def _minimal_config(name: str = "test_exp", replicates: int = 1) -> ExperimentConfig:
    """Create a fast experiment config for testing."""
    return ExperimentConfig(
        name=name,
        description="Test experiment",
        base={
            "world_width": 15,
            "world_height": 15,
            "max_ticks": 5,
            "num_agents": 2,
        },
        conditions=[
            ExperimentCondition("reactive", {"default_architecture": "reactive"}),
            ExperimentCondition("cautious", {"default_architecture": "cautious"}),
        ],
        replicates=replicates,
        seed_start=42,
        metrics=["agents_alive_at_end", "avg_survival_ticks"],
    )


class TestExperimentRunnerExecution:
    """Test actual experiment execution (fast configs)."""

    def test_run_all_returns_results(self):
        config = _minimal_config()
        runner = ExperimentRunner(config)
        results = runner.run_all()
        assert len(results) == 2  # 2 conditions × 1 replicate

    def test_run_all_captures_metrics(self):
        config = _minimal_config()
        runner = ExperimentRunner(config)
        results = runner.run_all()
        for result in results:
            assert "agents_alive_at_end" in result.metrics
            assert isinstance(result.metrics["agents_alive_at_end"], (int, float))

    def test_run_all_multi_replicate(self):
        config = _minimal_config(replicates=2)
        runner = ExperimentRunner(config)
        results = runner.run_all()
        assert len(results) == 4  # 2 conditions × 2 replicates

    def test_run_all_records_duration(self):
        config = _minimal_config()
        runner = ExperimentRunner(config)
        results = runner.run_all()
        for result in results:
            assert result.duration_seconds > 0

    def test_run_all_assigns_correct_condition_names(self):
        config = _minimal_config()
        runner = ExperimentRunner(config)
        results = runner.run_all()
        names = {r.condition_name for r in results}
        assert names == {"reactive", "cautious"}

    def test_run_all_assigns_correct_seeds(self):
        config = _minimal_config(replicates=2)
        runner = ExperimentRunner(config)
        results = runner.run_all()
        # Same condition should get different seeds per replicate
        reactive_results = [r for r in results if r.condition_name == "reactive"]
        seeds = [r.seed for r in reactive_results]
        assert len(set(seeds)) == 2  # Unique seeds per replicate


class TestReportGenerator:
    """Test report generation in various formats."""

    def _make_summaries(self) -> list[ConditionSummary]:
        """Create sample summaries for report testing."""
        results = [
            RunResult("cond_a", 0, 42, {"survival": 0.8, "cooperation": 0.5}, 1.0),
            RunResult("cond_a", 1, 43, {"survival": 0.9, "cooperation": 0.6}, 1.1),
            RunResult("cond_b", 0, 42, {"survival": 0.6, "cooperation": 0.3}, 0.9),
            RunResult("cond_b", 1, 43, {"survival": 0.7, "cooperation": 0.4}, 1.0),
        ]
        analyzer = ResultAnalyzer()
        return analyzer.summarize(results)

    def test_markdown_report_generation(self, tmp_path):
        config = _minimal_config()
        summaries = self._make_summaries()
        gen = ReportGenerator()
        output = str(tmp_path / "report.md")
        gen.to_markdown(config, summaries, output)
        content = Path(output).read_text()
        assert "# test_exp" in content
        assert "survival" in content
        assert "cooperation" in content

    def test_csv_report_generation(self, tmp_path):
        # ReportGenerator.to_csv takes list[RunResult], not summaries
        results = [
            RunResult("cond_a", 0, 42, {"survival": 0.8, "cooperation": 0.5}, 1.0),
            RunResult("cond_a", 1, 43, {"survival": 0.9, "cooperation": 0.6}, 1.1),
            RunResult("cond_b", 0, 42, {"survival": 0.6, "cooperation": 0.3}, 0.9),
            RunResult("cond_b", 1, 43, {"survival": 0.7, "cooperation": 0.4}, 1.0),
        ]
        gen = ReportGenerator()
        output = str(tmp_path / "report.csv")
        gen.to_csv(results, output)
        content = Path(output).read_text()
        assert "cond_a" in content
        assert "cond_b" in content

    def test_json_report_generation(self, tmp_path):
        summaries = self._make_summaries()
        gen = ReportGenerator()
        output = str(tmp_path / "report.json")
        gen.to_json(summaries, output)
        data = json.loads(Path(output).read_text())
        # ReportGenerator.to_json returns list of dicts with "condition", "n", "metrics"
        assert isinstance(data, list)
        assert len(data) > 0
        assert "condition" in data[0]


class TestBenchmarkRunner:
    """Test benchmark suite runner."""

    def test_validation_rejects_missing_dir(self):
        from cogniarch.experiments.benchmark import BenchmarkRunner
        with pytest.raises(ValueError, match="not found"):
            BenchmarkRunner("/nonexistent/path")

    def test_validation_rejects_empty_dir(self, tmp_path):
        from cogniarch.experiments.benchmark import BenchmarkRunner
        with pytest.raises(ValueError, match="No YAML"):
            BenchmarkRunner(str(tmp_path))

    def test_validation_accepts_dir_with_yaml(self, tmp_path):
        yaml_content = """
name: test_benchmark
description: test
base:
  world_width: 15
  world_height: 15
  max_ticks: 5
  num_agents: 2
conditions:
  - name: reactive
    overrides:
      default_architecture: reactive
replicates: 1
metrics:
  - agents_alive_at_end
"""
        (tmp_path / "test.yaml").write_text(yaml_content)
        from cogniarch.experiments.benchmark import BenchmarkRunner
        runner = BenchmarkRunner(str(tmp_path))
        assert runner.suite_dir == tmp_path
