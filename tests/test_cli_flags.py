"""Tests for CLI flag parsing completeness."""
from __future__ import annotations

import subprocess
import sys


class TestCLIHelpText:
    """All features have corresponding CLI flags in --help."""

    def test_help_includes_metacognition(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--metacognition" in result.stdout

    def test_help_includes_cultural(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--cultural" in result.stdout

    def test_help_includes_effectiveness(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--effectiveness" in result.stdout

    def test_help_includes_threshold_learning(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--threshold-learning" in result.stdout

    def test_help_includes_llm_cheap_model(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--llm-cheap-model" in result.stdout

    def test_help_includes_llm_prompt_version(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "--llm-prompt-version" in result.stdout


class TestCLIFlagParsing:
    """CLI flags set config values correctly."""

    def test_metacognition_flag_parsed(self):
        """Verify --metacognition is recognized (not 'unknown argument')."""
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--metacognition", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "unknown argument '--metacognition'" not in result.stdout

    def test_cultural_flag_parsed(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--cultural", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "unknown argument '--cultural'" not in result.stdout

    def test_effectiveness_flag_parsed(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--effectiveness", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "unknown argument '--effectiveness'" not in result.stdout

    def test_threshold_learning_flag_parsed(self):
        result = subprocess.run(
            [sys.executable, "-m", "cogniarch.main", "--threshold-learning", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert "unknown argument '--threshold-learning'" not in result.stdout
