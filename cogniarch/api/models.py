"""Pydantic models for API request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ========== Request Models ==========


class TickHookModel(BaseModel):
    """Tick hook configuration."""

    at_tick: int = Field(..., description="Tick number at which to execute this hook")
    action: str = Field(..., description="Hook action type (e.g., 'corrupt_traits', 'remove_agent')")
    params: dict[str, Any] = Field(default_factory=dict, description="Hook-specific parameters")


class ExperimentConditionModel(BaseModel):
    """Single experimental condition with config overrides."""

    name: str = Field(..., description="Condition name")
    overrides: dict[str, Any] = Field(default_factory=dict, description="SimulationConfig overrides")
    tick_hooks: list[TickHookModel] = Field(default_factory=list, description="Condition-specific tick hooks")


class ExperimentRequest(BaseModel):
    """Request to run an experiment (mirrors ExperimentConfig)."""

    name: str = Field(..., description="Experiment name")
    description: str = Field(default="", description="Experiment description")
    base: dict[str, Any] = Field(default_factory=dict, description="Base SimulationConfig overrides")
    conditions: list[ExperimentConditionModel] = Field(..., description="Experimental conditions")
    replicates: int = Field(default=5, description="Number of replicates per condition")
    seed_start: int = Field(default=42, description="Starting seed value")
    metrics: list[str] = Field(
        default_factory=lambda: [
            "agents_alive_at_end",
            "avg_survival_ticks",
            "total_cooperation_events",
        ],
        description="Metrics to collect",
    )
    output_dir: str = Field(default="data/experiments", description="Output directory for results")
    formats: list[str] = Field(default_factory=lambda: ["csv", "markdown"], description="Report formats")
    record_trajectories: bool = Field(default=False, description="Whether to record trajectories")
    trajectory_sample_count: int = Field(
        default=0,
        description="Record trajectories for first N replicates only (0 = use record_trajectories bool)",
    )
    tick_hooks: list[TickHookModel] = Field(default_factory=list, description="Global tick hooks")


class YamlExperimentRequest(BaseModel):
    """Request to run experiment from YAML text."""

    yaml_content: str = Field(..., description="YAML experiment configuration as text")


class AnalysisRequest(BaseModel):
    """Request to analyze a list of run results."""

    results: list[RunResultModel] = Field(..., description="List of run results to analyze")


# ========== Response Models ==========


class RunResultModel(BaseModel):
    """Single simulation run result."""

    condition_name: str = Field(..., description="Condition name")
    replicate: int = Field(..., description="Replicate number")
    seed: int = Field(..., description="Random seed used")
    metrics: dict[str, float] = Field(..., description="Collected metrics")
    duration_seconds: float = Field(..., description="Run duration in seconds")
    trajectory_path: str | None = Field(None, description="Path to trajectory file if recorded")


class MetricStatsModel(BaseModel):
    """Statistics for a single metric."""

    mean: float
    std: float
    min: float
    max: float
    ci_95_lower: float
    ci_95_upper: float


class ConditionSummaryModel(BaseModel):
    """Summary statistics for a single condition."""

    condition_name: str = Field(..., description="Condition name")
    n: int = Field(..., description="Number of replicates")
    metrics: dict[str, MetricStatsModel] = Field(..., description="Per-metric statistics")


class PairwiseComparisonModel(BaseModel):
    """Pairwise comparison between two conditions."""

    condition_a: str
    condition_b: str
    metric: str
    mean_diff: float
    effect_size: float


class ProvenanceModel(BaseModel):
    """Experiment provenance metadata."""

    experiment_id: str
    timestamp: str
    git_commit: str | None
    git_dirty: bool
    python_version: str
    platform_info: str
    autocog_version: str
    config_yaml_path: str
    config_yaml_hash: str
    config_resolved: dict[str, Any]
    seed_range: list[int]
    duration_seconds: float
    dependencies: dict[str, str]


class ExperimentResponse(BaseModel):
    """Response containing experiment results and summaries."""

    experiment_id: str = Field(..., description="Unique experiment ID")
    status: str = Field(..., description="Experiment status (completed, failed)")
    results: list[RunResultModel] = Field(..., description="Individual run results")
    summaries: list[ConditionSummaryModel] = Field(..., description="Per-condition summaries")
    comparisons: list[PairwiseComparisonModel] = Field(default_factory=list, description="Pairwise comparisons")
    provenance: ProvenanceModel | None = Field(None, description="Experiment provenance")
    error: str | None = Field(None, description="Error message if failed")


class ExperimentStatusResponse(BaseModel):
    """Status response for async experiment."""

    experiment_id: str = Field(..., description="Experiment ID")
    status: str = Field(..., description="Status: running, completed, failed")
    progress: dict[str, Any] | None = Field(None, description="Progress information if running")
    error: str | None = Field(None, description="Error message if failed")


class AnalysisResponse(BaseModel):
    """Response containing analysis results."""

    summaries: list[ConditionSummaryModel] = Field(..., description="Per-condition summaries")
    comparisons: list[PairwiseComparisonModel] = Field(..., description="Pairwise comparisons")


class RegistryEntryModel(BaseModel):
    """Single registry entry."""

    provenance: ProvenanceModel
    results_dir: str


class ExperimentListResponse(BaseModel):
    """List of experiments from registry."""

    experiments: list[RegistryEntryModel] = Field(..., description="List of registered experiments")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy", description="Service health status")
    version: str = Field(..., description="API version")
