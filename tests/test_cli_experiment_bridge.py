"""Tests that --experiment and --analyze flags delegate correctly."""
from __future__ import annotations

import sys
from unittest.mock import patch

import pytest


class TestExperimentFlag:
    """Test --experiment=FILE flag in main CLI."""

    def test_experiment_flag_calls_delegate(self, tmp_path):
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text("""
name: test
description: test
base:
  world_width: 8
  world_height: 8
  max_ticks: 5
  num_agents: 2
conditions:
  - name: reactive
    overrides:
      default_architecture: reactive
replicates: 1
seed_start: 42
metrics:
  - agents_alive_at_end
""")
        with patch("cogniarch.main._delegate_experiment") as mock_delegate, \
             patch.object(sys, "argv", ["cogniarch", f"--experiment={yaml_file}"]):
            from cogniarch.main import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0
        mock_delegate.assert_called_once()
        assert str(yaml_file) in mock_delegate.call_args[0][0]

    def test_experiment_flag_in_help(self, capsys):
        with patch.object(sys, "argv", ["cogniarch", "--help"]):
            with pytest.raises(SystemExit) as exc_info:
                from cogniarch.main import main
                main()
            assert exc_info.value.code == 0
        output = capsys.readouterr().out
        assert "--experiment" in output


class TestAnalyzeFlag:
    """Test --analyze=PATH flag in main CLI."""

    def test_analyze_flag_calls_delegate(self, tmp_path):
        with patch("cogniarch.main._delegate_analyze") as mock_delegate, \
             patch.object(sys, "argv", ["cogniarch", f"--analyze={tmp_path}"]):
            from cogniarch.main import main
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0
        mock_delegate.assert_called_once()
        assert str(tmp_path) in mock_delegate.call_args[0][0]

    def test_analyze_flag_in_help(self, capsys):
        with patch.object(sys, "argv", ["cogniarch", "--help"]):
            with pytest.raises(SystemExit) as exc_info:
                from cogniarch.main import main
                main()
            assert exc_info.value.code == 0
        output = capsys.readouterr().out
        assert "--analyze" in output
