"""Background experiment runner service with thread-safe tracking."""

from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass
from typing import Any

from cogniarch.experiments.analysis import ConditionSummary, ResultAnalyzer
from cogniarch.experiments.config import ExperimentCondition, ExperimentConfig, TickHook
from cogniarch.experiments.provenance import ExperimentProvenance
from cogniarch.experiments.runner import ExperimentRunner, RunResult

logger = logging.getLogger(__name__)


@dataclass
class ExperimentJob:
    """Represents a running or completed experiment job."""

    experiment_id: str
    status: str  # "running" | "completed" | "failed"
    results: list[RunResult] | None = None
    summaries: list[ConditionSummary] | None = None
    comparisons: list[dict] | None = None
    provenance: ExperimentProvenance | None = None
    error: str | None = None
    progress: dict[str, Any] | None = None


class RunnerService:
    """Manages background experiment execution with thread-safe tracking."""

    def __init__(self):
        """Initialize runner service."""
        self._jobs: dict[str, ExperimentJob] = {}
        self._lock = threading.Lock()
        self._analyzer = ResultAnalyzer()
        self._max_completed_jobs: int = 100

    def submit_experiment(
        self,
        config: ExperimentConfig,
        config_yaml_path: str | None = None,
    ) -> str:
        """Submit experiment to run in background thread.

        Args:
            config: Experiment configuration
            config_yaml_path: Optional path to YAML config for provenance

        Returns:
            Experiment ID
        """
        # Create runner to get experiment ID
        runner = ExperimentRunner(config, config_yaml_path=config_yaml_path)
        experiment_id = runner.get_experiment_id()

        # Create job entry
        job = ExperimentJob(
            experiment_id=experiment_id,
            status="running",
            progress={"total_runs": 0, "completed_runs": 0},
        )

        with self._lock:
            self._jobs[experiment_id] = job

        # Start background thread
        thread = threading.Thread(
            target=self._run_experiment_thread,
            args=(experiment_id, runner),
            daemon=True,
        )
        thread.start()

        return experiment_id

    def run_experiment_sync(
        self,
        config: ExperimentConfig,
        config_yaml_path: str | None = None,
    ) -> ExperimentJob:
        """Run experiment synchronously (blocking).

        Args:
            config: Experiment configuration
            config_yaml_path: Optional path to YAML config for provenance

        Returns:
            Completed ExperimentJob
        """
        runner = ExperimentRunner(config, config_yaml_path=config_yaml_path)
        experiment_id = runner.get_experiment_id()

        # Create job entry
        job = ExperimentJob(
            experiment_id=experiment_id,
            status="running",
            progress={"total_runs": 0, "completed_runs": 0},
        )

        with self._lock:
            self._jobs[experiment_id] = job

        # Run synchronously
        self._run_experiment(experiment_id, runner)

        # Return completed job (snapshot)
        with self._lock:
            return copy.copy(self._jobs[experiment_id])

    def get_status(self, experiment_id: str) -> ExperimentJob | None:
        """Get experiment status (returns a snapshot, safe to read without lock).

        Args:
            experiment_id: Experiment ID

        Returns:
            Shallow copy of ExperimentJob or None if not found
        """
        with self._lock:
            job = self._jobs.get(experiment_id)
            if job is None:
                return None
            # Return a shallow copy so readers can't see in-flight mutations
            return copy.copy(job)

    def list_experiments(self) -> list[str]:
        """List all tracked experiment IDs.

        Returns:
            List of experiment IDs
        """
        with self._lock:
            return list(self._jobs.keys())

    def _run_experiment_thread(self, experiment_id: str, runner: ExperimentRunner) -> None:
        """Run experiment in background thread.

        Args:
            experiment_id: Experiment ID
            runner: ExperimentRunner instance
        """
        self._run_experiment(experiment_id, runner)
        self._prune_completed_jobs()

    def _run_experiment(self, experiment_id: str, runner: ExperimentRunner) -> None:
        """Execute experiment and update job status.

        Args:
            experiment_id: Experiment ID
            runner: ExperimentRunner instance
        """
        try:
            # Setup progress callback
            total_runs = len(runner.config.conditions) * runner.config.replicates
            completed_runs = 0

            def progress_callback(condition: str, replicate: int, total: int) -> None:
                nonlocal completed_runs
                completed_runs += 1
                with self._lock:
                    if experiment_id in self._jobs:
                        self._jobs[experiment_id].progress = {
                            "total_runs": total_runs,
                            "completed_runs": completed_runs,
                            "current_condition": condition,
                            "current_replicate": replicate,
                        }

            # Run experiment
            results = runner.run_all(progress_callback=progress_callback)

            # Analyze results
            summaries = self._analyzer.summarize(results)
            comparisons = self._analyzer.pairwise_comparison(results)
            provenance = runner.get_provenance()

            # Update job to completed
            with self._lock:
                if experiment_id in self._jobs:
                    self._jobs[experiment_id].status = "completed"
                    self._jobs[experiment_id].results = results
                    self._jobs[experiment_id].summaries = summaries
                    self._jobs[experiment_id].comparisons = comparisons
                    self._jobs[experiment_id].provenance = provenance
                    self._jobs[experiment_id].progress = None

        except Exception as e:
            # Log full traceback for debugging; only store safe summary in job
            logger.error(
                "Experiment %s failed: %s", experiment_id, e, exc_info=True
            )
            error_msg = f"{type(e).__name__}: {str(e)[:200]}"
            with self._lock:
                if experiment_id in self._jobs:
                    self._jobs[experiment_id].status = "failed"
                    self._jobs[experiment_id].error = error_msg
                    self._jobs[experiment_id].progress = None

        # Prune after sync runs too
        self._prune_completed_jobs()

    def _prune_completed_jobs(self) -> None:
        """Remove oldest completed/failed jobs if exceeding max.

        Keeps running jobs intact; only prunes completed or failed.
        """
        with self._lock:
            completed = [
                (eid, job)
                for eid, job in self._jobs.items()
                if job.status in ("completed", "failed")
            ]
            if len(completed) <= self._max_completed_jobs:
                return
            # Sort by experiment_id (approximates creation order)
            completed.sort(key=lambda x: x[0])
            to_remove = len(completed) - self._max_completed_jobs
            for eid, _ in completed[:to_remove]:
                del self._jobs[eid]


def build_experiment_config_from_request(request_data: dict) -> ExperimentConfig:
    """Build ExperimentConfig from API request data.

    Args:
        request_data: Request dictionary (from Pydantic model)

    Returns:
        ExperimentConfig instance
    """
    # Parse tick hooks
    tick_hooks = []
    for hook_data in request_data.get("tick_hooks", []):
        tick_hooks.append(
            TickHook(
                at_tick=hook_data["at_tick"],
                action=hook_data["action"],
                params=hook_data.get("params", {}),
            )
        )

    # Parse conditions
    conditions = []
    for cond_data in request_data.get("conditions", []):
        # Parse condition-level tick hooks
        cond_hooks = []
        for hook_data in cond_data.get("tick_hooks", []):
            cond_hooks.append(
                TickHook(
                    at_tick=hook_data["at_tick"],
                    action=hook_data["action"],
                    params=hook_data.get("params", {}),
                )
            )

        conditions.append(
            ExperimentCondition(
                name=cond_data["name"],
                overrides=cond_data.get("overrides", {}),
                tick_hooks=cond_hooks,
            )
        )

    return ExperimentConfig(
        name=request_data["name"],
        description=request_data.get("description", ""),
        base=request_data.get("base", {}),
        conditions=conditions,
        replicates=request_data.get("replicates", 5),
        seed_start=request_data.get("seed_start", 42),
        metrics=request_data.get(
            "metrics",
            [
                "agents_alive_at_end",
                "avg_survival_ticks",
                "total_cooperation_events",
            ],
        ),
        output_dir=request_data.get("output_dir", "data/experiments"),
        formats=request_data.get("formats", ["csv", "markdown"]),
        record_trajectories=request_data.get("record_trajectories", False),
        trajectory_sample_count=request_data.get("trajectory_sample_count", 0),
        tick_hooks=tick_hooks,
    )
