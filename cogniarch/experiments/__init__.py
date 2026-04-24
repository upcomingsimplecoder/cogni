"""Experiment runner for systematic simulation studies.

Provides configuration, execution, analysis, and reporting tools for
running and analyzing multiple simulation conditions with replicates.
"""

from __future__ import annotations

from cogniarch.experiments.analysis import ConditionSummary, ResultAnalyzer
from cogniarch.experiments.config import ExperimentCondition, ExperimentConfig
from cogniarch.experiments.provenance import ExperimentProvenance, capture_provenance
from cogniarch.experiments.registry import ExperimentRegistry
from cogniarch.experiments.report import ReportGenerator
from cogniarch.experiments.runner import ExperimentRunner, RunResult

__all__ = [
    "ExperimentConfig",
    "ExperimentCondition",
    "ExperimentRunner",
    "RunResult",
    "ResultAnalyzer",
    "ConditionSummary",
    "ReportGenerator",
    "ExperimentProvenance",
    "capture_provenance",
    "ExperimentRegistry",
]
