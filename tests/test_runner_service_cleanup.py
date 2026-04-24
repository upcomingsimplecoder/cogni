"""Tests for job dictionary cleanup in RunnerService."""

from cogniarch.api.runner_service import ExperimentJob, RunnerService


def test_jobs_pruned_when_limit_exceeded():
    """Completed jobs should be pruned when limit exceeded."""
    service = RunnerService()

    for i in range(250):
        job = ExperimentJob(
            experiment_id=f"exp_{i:04d}",
            status="completed",
        )
        with service._lock:
            service._jobs[job.experiment_id] = job

    service._prune_completed_jobs()

    assert len(service._jobs) <= service._max_completed_jobs


def test_running_jobs_not_pruned():
    """Running jobs should never be pruned."""
    service = RunnerService()

    for i in range(100):
        job = ExperimentJob(
            experiment_id=f"exp_{i:04d}",
            status="completed" if i < 90 else "running",
        )
        with service._lock:
            service._jobs[job.experiment_id] = job

    service._prune_completed_jobs()

    running = [j for j in service._jobs.values() if j.status == "running"]
    assert len(running) == 10


def test_prune_noop_under_limit():
    """Pruning should do nothing when under the limit."""
    service = RunnerService()

    for i in range(5):
        job = ExperimentJob(
            experiment_id=f"exp_{i:04d}",
            status="completed",
        )
        with service._lock:
            service._jobs[job.experiment_id] = job

    service._prune_completed_jobs()
    assert len(service._jobs) == 5
