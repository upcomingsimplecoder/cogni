"""Tests for main.py CLI arg parsing and config assembly.

Tests the full flag→config pipeline without running actual simulations.
Uses monkeypatch on sys.argv and mocks on SimulationEngine.
"""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from cogniarch.config import SimulationConfig


class TestCLIArgParsing:
    """Test that CLI flags correctly configure SimulationConfig."""

    def _run_main_with_args(self, args: list[str]) -> SimulationConfig:
        """Run main() with given CLI args, capture the config passed to engine."""
        captured_config = None

        class FakeEngine:
            def __init__(self, config):
                nonlocal captured_config
                captured_config = config
                self.config = config  # Needed by trajectory recorder
                self.state = MagicMock(tick=0)
                # Mock registry with empty living_agents list and proper counts
                mock_registry = MagicMock()
                mock_registry.count_living = 0
                mock_registry.count_dead = 0
                mock_registry.living_agents.return_value = []
                self.registry = mock_registry
                self.agents = []
                self._perf_monitor = None

            def setup_multi_agent(self):
                pass

            def is_over(self):
                return True

            def step_all(self):
                return MagicMock()

        with patch("cogniarch.main.SimulationEngine", FakeEngine), \
             patch("cogniarch.main.Renderer") as mock_renderer, \
             patch.object(sys, "argv", ["cogniarch"] + args):
            mock_renderer.return_value = MagicMock()
            from cogniarch.main import main
            main()

        assert captured_config is not None
        return captured_config

    def test_default_config(self):
        config = self._run_main_with_args(["--headless"])
        assert config.num_agents == 5
        assert config.seed == 42
        assert config.llm_strategy_enabled is False

    def test_agents_flag(self):
        config = self._run_main_with_args(["--headless", "--agents=10"])
        assert config.num_agents == 10

    def test_seed_flag(self):
        config = self._run_main_with_args(["--headless", "--seed=123"])
        assert config.seed == 123

    def test_ticks_flag(self):
        config = self._run_main_with_args(["--headless", "--ticks=50"])
        assert config.max_ticks == 50

    def test_architecture_flag(self):
        config = self._run_main_with_args(["--headless", "--architecture=social"])
        assert config.default_architecture == "social"

    def test_llm_flags(self):
        config = self._run_main_with_args([
            "--headless", "--llm", "--llm-url=http://localhost:11434",
            "--model=test", "--llm-key=sk-test",
        ])
        assert config.llm_strategy_enabled is True
        assert config.llm_base_url == "http://localhost:11434"
        assert config.llm_model == "test"
        assert config.llm_api_key == "sk-test"

    def test_llm_url_normalization_strips_v1(self):
        config = self._run_main_with_args([
            "--headless", "--llm", "--llm-url=http://localhost:11434/v1",
            "--model=test",
        ])
        assert config.llm_base_url == "http://localhost:11434"

    def test_llm_url_normalization_strips_trailing_slash(self):
        config = self._run_main_with_args([
            "--headless", "--llm", "--llm-url=http://localhost:11434/",
            "--model=test",
        ])
        assert config.llm_base_url == "http://localhost:11434"

    def test_record_flag(self):
        config = self._run_main_with_args(["--headless", "--record"])
        assert config.trajectory_recording is True

    def test_tom_flag(self):
        config = self._run_main_with_args(["--headless", "--tom"])
        assert config.theory_of_mind_enabled is True

    def test_evolution_flag(self):
        config = self._run_main_with_args(["--headless", "--evolution"])
        assert config.evolution_enabled is True

    def test_coalitions_flag(self):
        config = self._run_main_with_args(["--headless", "--coalitions"])
        assert config.coalitions_enabled is True

    def test_language_flag(self):
        config = self._run_main_with_args(["--headless", "--language"])
        assert config.language_enabled is True

    def test_metacognition_flag(self):
        config = self._run_main_with_args(["--headless", "--metacognition"])
        assert config.metacognition_enabled is True

    def test_cultural_flag(self):
        config = self._run_main_with_args(["--headless", "--cultural"])
        assert config.cultural_transmission_enabled is True

    def test_effectiveness_flag(self):
        config = self._run_main_with_args(["--headless", "--effectiveness"])
        assert config.effectiveness_scoring_enabled is True

    def test_threshold_learning_flag(self):
        config = self._run_main_with_args(["--headless", "--threshold-learning"])
        assert config.threshold_learning_enabled is True

    def test_llm_cheap_model_flag(self):
        config = self._run_main_with_args([
            "--headless", "--llm", "--llm-url=http://localhost:11434",
            "--model=test", "--llm-cheap-model=fast-model",
        ])
        assert config.llm_cheap_model == "fast-model"

    def test_llm_prompt_version_flag(self):
        config = self._run_main_with_args([
            "--headless", "--llm", "--llm-url=http://localhost:11434",
            "--model=test", "--llm-prompt-version=v2_rich",
        ])
        assert config.llm_prompt_version == "v2_rich"

    def test_dashboard_flag_enables_recording(self):
        config = self._run_main_with_args(["--headless", "--dashboard"])
        assert config.trajectory_recording is True

    def test_checkpoint_flag(self):
        config = self._run_main_with_args(["--headless", "--checkpoint=50"])
        assert config.checkpoint_interval == 50


class TestCLIValidation:
    """Test CLI validation and error handling."""

    def test_llm_without_url_exits(self):
        with patch.object(sys, "argv", ["cogniarch", "--llm", "--headless"]):
            with pytest.raises(SystemExit) as exc_info:
                from cogniarch.main import main
                main()
            assert exc_info.value.code == 1

    def test_help_flag_exits_zero(self):
        with patch.object(sys, "argv", ["cogniarch", "--help"]):
            with pytest.raises(SystemExit) as exc_info:
                from cogniarch.main import main
                main()
            assert exc_info.value.code == 0

    def test_unknown_flag_prints_warning(self, capsys):
        """Unknown flags print warning but don't crash."""
        with patch("cogniarch.main.SimulationEngine") as mock_engine, \
             patch("cogniarch.main.Renderer") as mock_renderer, \
             patch.object(sys, "argv", ["cogniarch", "--headless", "--bogus-flag"]):
            mock_engine.return_value = MagicMock(
                state=MagicMock(tick=0),
                registry=MagicMock(count_living=0),
                agents=[],
                _perf_monitor=None,
            )
            mock_engine.return_value.is_over.return_value = True
            mock_engine.return_value.setup_multi_agent = MagicMock()
            mock_renderer.return_value = MagicMock()
            from cogniarch.main import main
            main()
        output = capsys.readouterr().out
        assert "unknown argument" in output.lower()


class TestCLISingleAgentMode:
    """Test --single flag triggers single-agent path."""

    def test_single_flag_calls_single_agent(self):
        with patch("cogniarch.main._run_single_agent") as mock_single, \
             patch("cogniarch.main._run_multi_agent") as mock_multi, \
             patch("cogniarch.main.SimulationEngine") as mock_engine, \
             patch("cogniarch.main.Renderer") as mock_renderer, \
             patch.object(sys, "argv", ["cogniarch", "--single", "--headless"]):
            mock_engine.return_value = MagicMock()
            mock_renderer.return_value = MagicMock()
            from cogniarch.main import main
            main()
        mock_single.assert_called_once()
        mock_multi.assert_not_called()
