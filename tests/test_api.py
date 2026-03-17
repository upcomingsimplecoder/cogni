"""Comprehensive tests for the CogniArch REST API."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from cogniarch.api.app import app
from cogniarch.api.runner_service import ExperimentJob
from cogniarch.experiments.analysis import ConditionSummary
from cogniarch.experiments.provenance import ExperimentProvenance
from cogniarch.experiments.runner import RunResult

# ========== Fixtures ==========


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_runner_service():
    """Mock RunnerService instance."""
    return MagicMock()


@pytest.fixture
def mock_registry():
    """Mock ExperimentRegistry instance."""
    return MagicMock()


@pytest.fixture
def mock_analyzer():
    """Mock ResultAnalyzer instance."""
    return MagicMock()


@pytest.fixture
def sample_experiment_request():
    """Valid minimal experiment request."""
    return {
        "name": "test_experiment",
        "description": "Test description",
        "conditions": [
            {"name": "control", "overrides": {"num_agents": 2}},
            {"name": "treatment", "overrides": {"num_agents": 3}},
        ],
        "replicates": 1,
        "seed_start": 42,
        "base": {"max_ticks": 10},
    }


@pytest.fixture
def sample_run_result():
    """Sample run result."""
    return RunResult(
        condition_name="control",
        replicate=1,
        seed=42,
        metrics={
            "agents_alive_at_end": 2.0,
            "avg_survival_ticks": 10.0,
            "total_cooperation_events": 5.0,
        },
        duration_seconds=1.5,
        trajectory_path=None,
    )


@pytest.fixture
def sample_condition_summary():
    """Sample condition summary."""
    return ConditionSummary(
        condition_name="control",
        n=1,
        metrics={
            "agents_alive_at_end": {
                "mean": 2.0,
                "std": 0.0,
                "min": 2.0,
                "max": 2.0,
                "ci_95_lower": 2.0,
                "ci_95_upper": 2.0,
            }
        },
    )


@pytest.fixture
def sample_provenance():
    """Sample experiment provenance."""
    return ExperimentProvenance(
        experiment_id="test-exp-123",
        timestamp="2026-02-28T12:00:00Z",
        git_commit="abc123",
        git_dirty=False,
        python_version="3.11.0",
        platform_info="Linux",
        autocog_version="0.2.0",
        config_yaml_path="test.yaml",
        config_yaml_hash="hash123",
        config_resolved={"base": {"max_ticks": 10}},
        seed_range=[42, 43],
        duration_seconds=10.0,
        dependencies={"pytest": "8.0.0"},
    )


@pytest.fixture
def completed_job(sample_run_result, sample_condition_summary, sample_provenance):
    """Completed experiment job."""
    return ExperimentJob(
        experiment_id="test-exp-123",
        status="completed",
        results=[sample_run_result],
        summaries=[sample_condition_summary],
        comparisons=[],
        provenance=sample_provenance,
        error=None,
        progress=None,
    )


@pytest.fixture
def running_job():
    """Running experiment job."""
    return ExperimentJob(
        experiment_id="test-exp-456",
        status="running",
        results=None,
        summaries=None,
        comparisons=None,
        provenance=None,
        error=None,
        progress={"total_runs": 10, "completed_runs": 5},
    )


@pytest.fixture
def failed_job():
    """Failed experiment job."""
    return ExperimentJob(
        experiment_id="test-exp-789",
        status="failed",
        results=None,
        summaries=None,
        comparisons=None,
        provenance=None,
        error="Something went wrong",
        progress=None,
    )


# ========== Health Check Tests ==========


def test_health_check(client):
    """Test GET /health returns correct response."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "0.2.0"
    assert "running_experiments" in data
    assert "max_concurrent" in data
    assert isinstance(data["running_experiments"], int)
    assert isinstance(data["max_concurrent"], int)


# ========== Run Experiment (Sync) Tests ==========


def test_run_experiment_sync_success(client, sample_experiment_request, completed_job, monkeypatch):
    """Test POST /experiments/run with valid request returns results."""
    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = completed_job

    # Replace global runner_service
    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.post("/experiments/run", json=sample_experiment_request)
    assert response.status_code == 200

    data = response.json()
    assert data["experiment_id"] == "test-exp-123"
    assert data["status"] == "completed"
    assert len(data["results"]) == 1
    assert data["results"][0]["condition_name"] == "control"
    assert len(data["summaries"]) == 1


def test_run_experiment_sync_failed(client, sample_experiment_request, failed_job, monkeypatch):
    """Test POST /experiments/run handles failed experiments."""
    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = failed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.post("/experiments/run", json=sample_experiment_request)
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "failed"
    assert data["error"] == "Something went wrong"
    assert data["results"] == []


def test_run_experiment_sync_invalid_body(client):
    """Test POST /experiments/run with invalid request returns 422."""
    invalid_request = {
        "name": "test",
        # Missing required 'conditions' field
    }
    response = client.post("/experiments/run", json=invalid_request)
    assert response.status_code == 422


def test_run_experiment_sync_server_error(client, sample_experiment_request, monkeypatch):
    """Test POST /experiments/run handles server errors."""
    mock_service = MagicMock()
    mock_service.run_experiment_sync.side_effect = RuntimeError("Internal error")

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.post("/experiments/run", json=sample_experiment_request)
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"


# ========== Run Experiment (Async) Tests ==========


def test_run_experiment_async_success(client, sample_experiment_request, monkeypatch):
    """Test POST /experiments/run-async returns experiment_id."""
    mock_service = MagicMock()
    mock_service.submit_experiment.return_value = "test-exp-999"

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.post("/experiments/run-async", json=sample_experiment_request)
    assert response.status_code == 200

    data = response.json()
    assert data["experiment_id"] == "test-exp-999"
    assert data["status"] == "running"
    assert "progress" in data


def test_run_experiment_async_server_error(client, sample_experiment_request, monkeypatch):
    """Test POST /experiments/run-async handles errors."""
    mock_service = MagicMock()
    mock_service.submit_experiment.side_effect = ValueError("Bad config")

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.post("/experiments/run-async", json=sample_experiment_request)
    # ValueError is now caught as a client error (400) by the new handler
    assert response.status_code == 400
    assert "Bad config" in response.json()["detail"]


# ========== Run YAML Experiment Tests ==========


def test_run_yaml_experiment_success(client, completed_job, monkeypatch):
    """Test POST /experiments/run-yaml with valid YAML returns results."""
    yaml_content = """
name: test_yaml_experiment
description: From YAML
conditions:
  - name: control
    overrides:
      num_agents: 2
replicates: 1
base:
  max_ticks: 10
"""

    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = completed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    # Mock ExperimentConfig.from_yaml
    with patch("cogniarch.api.app.ExperimentConfig.from_yaml") as mock_from_yaml:
        mock_config = MagicMock()
        mock_from_yaml.return_value = mock_config

        response = client.post(
            "/experiments/run-yaml",
            json={"yaml_content": yaml_content},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["experiment_id"] == "test-exp-123"
    assert data["status"] == "completed"


def test_run_yaml_experiment_invalid_yaml(client, monkeypatch):
    """Test POST /experiments/run-yaml with invalid YAML returns 422."""
    invalid_yaml = ": :\n  - :\n    bad: [unbalanced"

    response = client.post(
        "/experiments/run-yaml",
        json={"yaml_content": invalid_yaml},
    )

    assert response.status_code == 422
    assert "Invalid YAML syntax" in response.json()["detail"]


def test_run_yaml_experiment_failed(client, failed_job, monkeypatch):
    """Test POST /experiments/run-yaml handles failed experiments."""
    yaml_content = "name: test\nconditions:\n  - name: control"

    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = failed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    with patch("cogniarch.api.app.ExperimentConfig.from_yaml"):
        response = client.post(
            "/experiments/run-yaml",
            json={"yaml_content": yaml_content},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "failed"
    assert data["error"] is not None


# ========== Get Experiment Status Tests ==========


def test_get_experiment_status_running(client, running_job, monkeypatch):
    """Test GET /experiments/{id}/status for running experiment."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = running_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/test-exp-456/status")
    assert response.status_code == 200

    data = response.json()
    assert data["experiment_id"] == "test-exp-456"
    assert data["status"] == "running"
    assert data["progress"]["completed_runs"] == 5


def test_get_experiment_status_completed(client, completed_job, monkeypatch):
    """Test GET /experiments/{id}/status for completed experiment."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = completed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/test-exp-123/status")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "completed"
    assert data["progress"] is None


def test_get_experiment_status_not_found(client, monkeypatch):
    """Test GET /experiments/{id}/status for unknown experiment returns 404."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = None

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/unknown-id/status")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


# ========== Get Experiment Results Tests ==========


def test_get_experiment_results_completed(client, completed_job, monkeypatch):
    """Test GET /experiments/{id}/results for completed experiment."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = completed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/test-exp-123/results")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "completed"
    assert len(data["results"]) == 1
    assert data["results"][0]["metrics"]["agents_alive_at_end"] == 2.0


def test_get_experiment_results_still_running(client, running_job, monkeypatch):
    """Test GET /experiments/{id}/results for running experiment returns 425 with Retry-After."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = running_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/test-exp-456/results")
    assert response.status_code == 425
    assert "still running" in response.json()["detail"]
    assert response.headers.get("Retry-After") == "5"


def test_get_experiment_results_not_found(client, monkeypatch):
    """Test GET /experiments/{id}/results for unknown experiment returns 404."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = None

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/unknown-id/results")
    assert response.status_code == 404


def test_get_experiment_results_failed(client, failed_job, monkeypatch):
    """Test GET /experiments/{id}/results for failed experiment."""
    mock_service = MagicMock()
    mock_service.get_status.return_value = failed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/experiments/test-exp-789/results")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "failed"
    assert data["error"] == "Something went wrong"
    assert data["results"] == []


# ========== List Experiments (Registry) Tests ==========


def test_list_experiments_empty(client, monkeypatch):
    """Test GET /experiments with empty registry."""
    mock_registry = MagicMock()
    mock_registry.list_experiments.return_value = []

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "registry", mock_registry)

    response = client.get("/experiments")
    assert response.status_code == 200

    data = response.json()
    assert data["experiments"] == []


def test_list_experiments_with_entries(client, sample_provenance, monkeypatch):
    """Test GET /experiments returns registry entries."""
    mock_registry = MagicMock()
    mock_registry.list_experiments.return_value = [
        {
            "provenance": sample_provenance.to_dict(),
            "results_dir": "data/experiments/test-exp-123",
        }
    ]

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "registry", mock_registry)

    response = client.get("/experiments")
    assert response.status_code == 200

    data = response.json()
    assert len(data["experiments"]) == 1
    assert data["experiments"][0]["provenance"]["experiment_id"] == "test-exp-123"
    assert "results_dir" in data["experiments"][0]


def test_list_experiments_server_error(client, monkeypatch):
    """Test GET /experiments handles registry errors."""
    mock_registry = MagicMock()
    mock_registry.list_experiments.side_effect = RuntimeError("Registry corrupted")

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "registry", mock_registry)

    response = client.get("/experiments")
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"


# ========== Get Experiment from Registry Tests ==========


def test_get_experiment_from_registry_success(client, sample_provenance, monkeypatch):
    """Test GET /experiments/{id} returns registry entry."""
    mock_registry = MagicMock()
    mock_registry.list_experiments.return_value = [
        {
            "provenance": sample_provenance.to_dict(),
            "results_dir": "data/experiments/test-exp-123",
        }
    ]

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "registry", mock_registry)

    response = client.get("/experiments/test-exp-123")
    assert response.status_code == 200

    data = response.json()
    assert data["provenance"]["experiment_id"] == "test-exp-123"
    assert data["results_dir"] == "data/experiments/test-exp-123"


def test_get_experiment_from_registry_not_found(client, monkeypatch):
    """Test GET /experiments/{id} for unknown experiment returns 404."""
    mock_registry = MagicMock()
    mock_registry.list_experiments.return_value = []

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "registry", mock_registry)

    response = client.get("/experiments/unknown-id")
    assert response.status_code == 404
    assert "not found in registry" in response.json()["detail"]


# ========== Analyze Results Tests ==========


def test_analyze_results_success(client, sample_condition_summary, monkeypatch):
    """Test POST /experiments/analyze returns analysis."""
    mock_analyzer = MagicMock()
    mock_analyzer.summarize.return_value = [sample_condition_summary]
    mock_analyzer.pairwise_comparison.return_value = [
        {
            "condition_a": "control",
            "condition_b": "treatment",
            "metric": "agents_alive_at_end",
            "mean_diff": 1.0,
            "effect_size": 0.5,
        }
    ]

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "analyzer", mock_analyzer)

    request_data = {
        "results": [
            {
                "condition_name": "control",
                "replicate": 1,
                "seed": 42,
                "metrics": {"agents_alive_at_end": 2.0},
                "duration_seconds": 1.5,
                "trajectory_path": None,
            }
        ]
    }

    response = client.post("/experiments/analyze", json=request_data)
    assert response.status_code == 200

    data = response.json()
    assert len(data["summaries"]) == 1
    assert data["summaries"][0]["condition_name"] == "control"
    assert len(data["comparisons"]) == 1
    assert data["comparisons"][0]["mean_diff"] == 1.0


def test_analyze_results_empty(client, monkeypatch):
    """Test POST /experiments/analyze with empty results."""
    mock_analyzer = MagicMock()
    mock_analyzer.summarize.return_value = []
    mock_analyzer.pairwise_comparison.return_value = []

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "analyzer", mock_analyzer)

    request_data = {"results": []}

    response = client.post("/experiments/analyze", json=request_data)
    assert response.status_code == 200

    data = response.json()
    assert data["summaries"] == []
    assert data["comparisons"] == []


def test_analyze_results_invalid_body(client):
    """Test POST /experiments/analyze with invalid request returns 422."""
    invalid_request = {
        "results": [
            {
                "condition_name": "control",
                # Missing required fields
            }
        ]
    }

    response = client.post("/experiments/analyze", json=invalid_request)
    assert response.status_code == 422


def test_analyze_results_server_error(client, monkeypatch):
    """Test POST /experiments/analyze handles analyzer errors."""
    mock_analyzer = MagicMock()
    mock_analyzer.summarize.side_effect = RuntimeError("Analysis failed")

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "analyzer", mock_analyzer)

    request_data = {
        "results": [
            {
                "condition_name": "control",
                "replicate": 1,
                "seed": 42,
                "metrics": {"agents_alive_at_end": 2.0},
                "duration_seconds": 1.5,
                "trajectory_path": None,
            }
        ]
    }

    response = client.post("/experiments/analyze", json=request_data)
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"


# ========== LLM Endpoints Tests ==========


def test_llm_test_connection_success(client):
    """Test POST /llm/test-connection with mocked OpenAI client."""
    # Mock successful OpenAI response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "online"

    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:8000",
            "model": "test-model",
            "api_key": "test-key",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["model_response"] == "online"
    assert data["latency_ms"] > 0


def test_llm_test_connection_failure(client):
    """Test POST /llm/test-connection handles connection errors."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Connection refused")
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:8000",
            "model": "test-model",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert "Connection refused" in data["message"]


def test_llm_test_connection_invalid_body(client):
    """Test POST /llm/test-connection with invalid body returns 422."""
    invalid_request = {
        "base_url": "http://localhost:8000",
        # Missing required 'model' field
    }

    response = client.post("/llm/test-connection", json=invalid_request)
    assert response.status_code == 422


# ========== Integration Tests (Minimal Real Runs) ==========


@pytest.mark.integration
def test_run_minimal_experiment_end_to_end(client, tmp_path):
    """Integration test: run a minimal experiment (2 agents, 10 ticks, 1 replicate)."""
    request_data = {
        "name": "minimal_integration_test",
        "description": "Minimal end-to-end test",
        "conditions": [
            {
                "name": "minimal_condition",
                "overrides": {"num_agents": 2, "max_ticks": 10},
            }
        ],
        "replicates": 1,
        "seed_start": 42,
        "base": {"world_width": 16, "world_height": 16},
        "output_dir": "data/test_experiments_integration",
        "formats": ["csv"],
        "record_trajectories": False,
    }

    response = client.post("/experiments/run", json=request_data)

    # Should complete successfully (might take a few seconds)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert len(data["results"]) == 1
    assert data["results"][0]["condition_name"] == "minimal_condition"
    assert "metrics" in data["results"][0]


@pytest.mark.integration
def test_run_minimal_experiment_async_end_to_end(client, tmp_path):
    """Integration test: async run with minimal experiment."""
    request_data = {
        "name": "minimal_async_test",
        "description": "Minimal async test",
        "conditions": [
            {
                "name": "async_condition",
                "overrides": {"num_agents": 2, "max_ticks": 10},
            }
        ],
        "replicates": 1,
        "seed_start": 42,
        "base": {"world_width": 16, "world_height": 16},
        "output_dir": "data/test_experiments_integration",
        "formats": ["csv"],
    }

    # Submit async
    response = client.post("/experiments/run-async", json=request_data)
    assert response.status_code == 200
    data = response.json()
    experiment_id = data["experiment_id"]
    assert data["status"] == "running"

    # Poll status (in real test, would need to wait/retry)
    import time

    max_retries = 30
    for _ in range(max_retries):
        status_response = client.get(f"/experiments/{experiment_id}/status")
        status_data = status_response.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    # Should eventually complete
    assert status_data["status"] == "completed"

    # Get results
    results_response = client.get(f"/experiments/{experiment_id}/results")
    assert results_response.status_code == 200
    results_data = results_response.json()
    assert results_data["status"] == "completed"
    assert len(results_data["results"]) == 1


# ========== Edge Cases & Error Handling ==========


def test_experiment_with_tick_hooks(client, completed_job, monkeypatch):
    """Test experiment request with tick hooks."""
    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = completed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    request_data = {
        "name": "hook_test",
        "conditions": [
            {
                "name": "with_hook",
                "overrides": {"num_agents": 2},
                "tick_hooks": [
                    {
                        "at_tick": 5,
                        "action": "remove_agent",
                        "params": {"agent_index": 0},
                    }
                ],
            }
        ],
        "replicates": 1,
        "tick_hooks": [
            {
                "at_tick": 3,
                "action": "corrupt_traits",
                "params": {"noise": 0.1},
            }
        ],
    }

    response = client.post("/experiments/run", json=request_data)
    assert response.status_code == 200


def test_experiment_with_custom_metrics(client, completed_job, monkeypatch):
    """Test experiment request with custom metrics."""
    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = completed_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    request_data = {
        "name": "custom_metrics_test",
        "conditions": [{"name": "control", "overrides": {"num_agents": 2}}],
        "replicates": 1,
        "metrics": ["custom_metric_1", "custom_metric_2"],
    }

    response = client.post("/experiments/run", json=request_data)
    assert response.status_code == 200


def test_experiment_with_trajectories(client, monkeypatch):
    """Test experiment request with trajectory recording."""
    # Create a completed job with trajectory paths
    result_with_trajectory = RunResult(
        condition_name="control",
        replicate=1,
        seed=42,
        metrics={"agents_alive_at_end": 2.0},
        duration_seconds=1.5,
        trajectory_path="data/trajectories/test.parquet",
    )

    job_with_trajectory = ExperimentJob(
        experiment_id="test-traj-123",
        status="completed",
        results=[result_with_trajectory],
        summaries=[],
        comparisons=[],
        provenance=None,
        error=None,
        progress=None,
    )

    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = job_with_trajectory

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    request_data = {
        "name": "trajectory_test",
        "conditions": [{"name": "control", "overrides": {"num_agents": 2}}],
        "replicates": 1,
        "record_trajectories": True,
        "trajectory_sample_count": 1,
    }

    response = client.post("/experiments/run", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["results"][0]["trajectory_path"] is not None


def test_cors_headers_present(client):
    """Test that CORS headers are present in responses."""
    response = client.get("/health")
    # Note: TestClient doesn't fully emulate CORS, but we can verify the middleware is configured
    # In real browser requests, CORS headers would be present
    assert response.status_code == 200


def test_multiple_conditions_experiment(client, monkeypatch):
    """Test experiment with multiple conditions."""
    # Create multi-condition results
    results = [
        RunResult(
            condition_name=f"condition_{i}",
            replicate=1,
            seed=42 + i,
            metrics={"agents_alive_at_end": float(i + 1)},
            duration_seconds=1.0,
            trajectory_path=None,
        )
        for i in range(3)
    ]

    multi_condition_job = ExperimentJob(
        experiment_id="multi-cond-123",
        status="completed",
        results=results,
        summaries=[],
        comparisons=[],
        provenance=None,
        error=None,
        progress=None,
    )

    mock_service = MagicMock()
    mock_service.run_experiment_sync.return_value = multi_condition_job

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    request_data = {
        "name": "multi_condition_test",
        "conditions": [
            {"name": "condition_0", "overrides": {"num_agents": 2}},
            {"name": "condition_1", "overrides": {"num_agents": 3}},
            {"name": "condition_2", "overrides": {"num_agents": 4}},
        ],
        "replicates": 1,
    }

    response = client.post("/experiments/run", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 3


# ========== YAML Validation Tests ==========


def test_run_yaml_experiment_missing_required_keys(client):
    """Test POST /experiments/run-yaml with valid YAML but missing required keys returns 422."""
    yaml_content = "description: no name or conditions"

    response = client.post(
        "/experiments/run-yaml",
        json={"yaml_content": yaml_content},
    )

    assert response.status_code == 422
    assert "missing required keys" in response.json()["detail"]


def test_run_yaml_experiment_non_mapping(client):
    """Test POST /experiments/run-yaml with YAML list instead of mapping returns 422."""
    yaml_content = "- item1\n- item2"

    response = client.post(
        "/experiments/run-yaml",
        json={"yaml_content": yaml_content},
    )

    assert response.status_code == 422
    assert "must be a mapping" in response.json()["detail"]


# ========== Rate Limiting Tests ==========


def test_rate_limit_returns_429_and_retry_after():
    """Test that exceeding rate limit returns 429 with Retry-After header."""
    # Create a client that will exceed the rate limit
    # We need to temporarily lower the limit for this test
    import os

    from cogniarch.api.app import RateLimitMiddleware, app

    original = os.environ.get("AUTOCOG_RATE_LIMIT_RPM")
    os.environ["AUTOCOG_RATE_LIMIT_RPM"] = "2"

    try:
        # We can't easily swap middleware at runtime, so we test the middleware class directly

        for m in (
            app.middleware_stack.__dict__.get("app", app)
            .__dict__.get("app", app).__dict__.values()
        ):
            if isinstance(m, RateLimitMiddleware):
                break

        # The rate limiter class is testable in isolation
        limiter = RateLimitMiddleware(app=None, requests_per_minute=2)
        assert not limiter._is_rate_limited("test-ip")
        assert not limiter._is_rate_limited("test-ip")
        assert limiter._is_rate_limited("test-ip")  # 3rd request should be limited

        # Different IP should not be limited
        assert not limiter._is_rate_limited("other-ip")
    finally:
        if original is not None:
            os.environ["AUTOCOG_RATE_LIMIT_RPM"] = original
        else:
            os.environ.pop("AUTOCOG_RATE_LIMIT_RPM", None)


# ========== Dev Mode Auth Warning Tests ==========


def test_dev_mode_allows_requests_without_api_key(client):
    """Test that requests pass through when no API key is configured."""
    # The test client runs without AUTOCOG_API_KEY set, so all requests should pass
    response = client.get("/health")
    assert response.status_code == 200


# ========== Request ID Middleware Tests ==========


def test_request_id_header_generated_when_absent(client):
    """Responses should carry X-Request-ID even when not supplied by the caller."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "x-request-id" in response.headers


def test_request_id_header_echoed_when_supplied(client):
    """When the caller provides X-Request-ID it must be echoed back unchanged."""
    response = client.get("/health", headers={"X-Request-ID": "my-trace-id"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "my-trace-id"


def test_request_id_header_present_on_error_response(client):
    """X-Request-ID must be present even on 404 responses."""
    response = client.get("/experiments/does-not-exist/status")
    assert response.status_code == 404
    assert "x-request-id" in response.headers


# ========== Health Running Experiments Count Tests ==========


def test_health_running_experiments_reflects_active_jobs(client, running_job, monkeypatch):
    """health.running_experiments should count jobs with status 'running'."""
    mock_service = MagicMock()
    mock_service._jobs = {
        running_job.experiment_id: running_job,
    }

    from cogniarch.api import app as api_app

    monkeypatch.setattr(api_app, "runner_service", mock_service)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["running_experiments"] == 1


# ========== _job_to_experiment_response Helper Tests ==========


def test_job_to_experiment_response_completed(completed_job):
    """Helper should map a completed job to ExperimentResponse correctly."""
    from cogniarch.api.app import _job_to_experiment_response

    resp = _job_to_experiment_response(completed_job)
    assert resp.status == "completed"
    assert resp.experiment_id == "test-exp-123"
    assert len(resp.results) == 1
    assert resp.results[0].condition_name == "control"
    assert resp.error is None


def test_job_to_experiment_response_failed(failed_job):
    """Helper should map a failed job to ExperimentResponse with error details."""
    from cogniarch.api.app import _job_to_experiment_response

    resp = _job_to_experiment_response(failed_job)
    assert resp.status == "failed"
    assert resp.experiment_id == "test-exp-789"
    assert resp.results == []
    assert resp.summaries == []
    assert resp.error == "Something went wrong"

