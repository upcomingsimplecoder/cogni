"""Data analysis toolkit for AUTOCOG trajectories.

This package provides tools to analyze trajectory data and generate research insights:
- TraitBehaviorAnalyzer: Correlate personality traits with behavioral outcomes
- SurvivalAnalyzer: Survival statistics and predictors
- BehavioralAnalyzer: Behavioral fingerprints and pattern detection
- DatasetAggregator: Combine multiple runs for cross-run analysis
- AnalysisReportGenerator: Auto-generate comprehensive reports
"""

from cogniarch.analysis.aggregator import AggregateDataset, DatasetAggregator
from cogniarch.analysis.behavioral import BehavioralAnalyzer
from cogniarch.analysis.correlations import TraitBehaviorAnalyzer
from cogniarch.analysis.reports import AnalysisReportGenerator
from cogniarch.analysis.survival import SurvivalAnalyzer

__all__ = [
    "TraitBehaviorAnalyzer",
    "SurvivalAnalyzer",
    "BehavioralAnalyzer",
    "DatasetAggregator",
    "AggregateDataset",
    "AnalysisReportGenerator",
]
