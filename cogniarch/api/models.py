"""Pydantic models for API request/response schemas."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field, field_validator

# ========== Request Models ==========


class TickHookModel(BaseModel):
    """Tick hook configuration."""

    at_tick: int = Field(
        ..., ge=0, description="Tick number at which to execute this hook"
    )
    action: str = Field(
        ..., description="Hook action type (e.g., 'corrupt_traits', 'remove_agent')"
    )
    params: dict[str, Any] = Field(
        default_factory=dict, description="Hook-specific parameters"
    )

    @field_validator("params")
    @classmethod
    def validate_params_size(cls, v: dict) -> dict:
        if len(v) > 20:
            raise ValueError(f"Too many hook params ({len(v)}, max 20)")
        return v


class ExperimentConditionModel(BaseModel):
    """Single experimental condition with config overrides."""

    name: str = Field(
        ..., min_length=1, max_length=200, description="Condition name"
    )
    overrides: dict[str, Any] = Field(
        default_factory=dict, description="SimulationConfig overrides"
    )
    tick_hooks: list[TickHookModel] = Field(
        default_factory=list, description="Condition-specific tick hooks"
    )

    @field_validator("overrides")
    @classmethod
    def validate_overrides_size(cls, v: dict) -> dict:
        if len(v) > 50:
            raise ValueError(f"Too many overrides ({len(v)}, max 50)")
        return v


class ExperimentRequest(BaseModel):
    """Request to run an experiment (mirrors ExperimentConfig)."""

    name: str = Field(
        ..., min_length=1, max_length=200, description="Experiment name"
    )
    description: str = Field(
        default="", max_length=2000, description="Experiment description"
    )
    base: dict[str, Any] = Field(
        default_factory=dict, description="Base SimulationConfig overrides"
    )
    conditions: list[ExperimentConditionModel] = Field(
        ..., description="Experimental conditions"
    )
    replicates: int = Field(
        default=5, ge=1, le=100, description="Number of replicates per condition"
    )
    seed_start: int = Field(
        default=42, ge=0, description="Starting seed value"
    )
    metrics: list[str] = Field(
        default_factory=lambda: [
            "agents_alive_at_end",
            "avg_survival_ticks",
            "total_cooperation_events",
        ],
        description="Metrics to collect",
    )
    output_dir: str = Field(
        default="data/experiments",
        max_length=500,
        description="Output directory for results",
    )
    formats: list[str] = Field(
        default_factory=lambda: ["csv", "markdown"], description="Report formats"
    )
    record_trajectories: bool = Field(
        default=False, description="Whether to record trajectories"
    )
    trajectory_sample_count: int = Field(
        default=0,
        ge=0,
        le=1000,
        description=(
            "Record trajectories for first N replicates only "
            "(0 = use record_trajectories bool)"
        ),
    )
    tick_hooks: list[TickHookModel] = Field(
        default_factory=list, description="Global tick hooks"
    )

    @field_validator("base")
    @classmethod
    def validate_base_size(cls, v: dict) -> dict:
        if len(v) > 50:
            raise ValueError(f"Too many base config keys ({len(v)}, max 50)")
        return v

    @field_validator("conditions")
    @classmethod
    def validate_conditions_count(cls, v: list) -> list:
        if len(v) > 50:
            raise ValueError(f"Too many conditions ({len(v)}, max 50)")
        if len(v) == 0:
            raise ValueError("At least one condition is required")
        return v

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, v: str) -> str:
        if ".." in v:
            raise ValueError("output_dir must not contain '..'")
        if os.path.isabs(v):
            raise ValueError("output_dir must be a relative path")
        return v


class YamlExperimentRequest(BaseModel):
    """Request to run experiment from YAML text."""

    yaml_content: str = Field(
        ...,
        max_length=1_048_576,
        description="YAML experiment configuration as text (max 1MB)",
    )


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
    comparisons: list[PairwiseComparisonModel] = Field(
        default_factory=list, description="Pairwise comparisons"
    )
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
    running_experiments: int = Field(default=0, description="Currently running experiments")
    max_concurrent: int = Field(default=0, description="Max concurrent experiments")
