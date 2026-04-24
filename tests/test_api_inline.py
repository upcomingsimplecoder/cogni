"""Basic smoke tests for the API.

Run with: pytest cogniarch/api/test_api.py -v
"""

from fastapi.testclient import TestClient

from cogniarch.api.app import app

client = TestClient(app)


def test_health_check():
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_run_minimal_experiment_sync():
    """Test running a minimal experiment synchronously."""
    experiment = {
        "name": "minimal_test",
        "description": "Minimal experiment for testing",
        "base": {
            "max_ticks": 10,  # Very short
            "num_agents": 2,
            "world_width": 16,  # Min size required by spawn logic
            "world_height": 16,
        },
        "conditions": [
            {"name": "baseline", "overrides": {}},
        ],
        "replicates": 1,  # Single replicate
        "metrics": ["agents_alive_at_end"],
    }

    response = client.post("/experiments/run", json=experiment)
    assert response.status_code == 200

    data = response.json()
    if data["status"] == "failed":
        print(f"Experiment failed with error: {data.get('error')}")
    assert data["status"] == "completed", (
        f"Expected completed, got {data['status']}. Error: {data.get('error')}"
    )
    assert "experiment_id" in data
    assert len(data["results"]) == 1  # 1 condition × 1 replicate
    assert len(data["summaries"]) == 1
    assert data["summaries"][0]["condition_name"] == "baseline"


def test_run_experiment_async():
    """Test running experiment asynchronously."""
    experiment = {
        "name": "async_test",
        "description": "Async test",
        "base": {"max_ticks": 5, "num_agents": 2},
        "conditions": [{"name": "test", "overrides": {}}],
        "replicates": 1,
    }

    # Submit
    response = client.post("/experiments/run-async", json=experiment)
    assert response.status_code == 200

    data = response.json()
    experiment_id = data["experiment_id"]
    assert data["status"] == "running"

    # Check status (may already be completed for such a short experiment)
    status_response = client.get(f"/experiments/{experiment_id}/status")
    assert status_response.status_code == 200

    status_data = status_response.json()
    assert status_data["status"] in ["running", "completed"]


def test_analyze_results():
    """Test analysis endpoint."""
    results = [
        {
            "condition_name": "control",
            "replicate": 0,
            "seed": 42,
            "metrics": {"metric_a": 10.0},
            "duration_seconds": 1.0,
        },
        {
            "condition_name": "control",
            "replicate": 1,
            "seed": 43,
            "metrics": {"metric_a": 11.0},
            "duration_seconds": 1.0,
        },
        {
            "condition_name": "treatment",
            "replicate": 0,
            "seed": 42,
            "metrics": {"metric_a": 15.0},
            "duration_seconds": 1.0,
        },
    ]

    response = client.post("/experiments/analyze", json={"results": results})
    assert response.status_code == 200

    data = response.json()
    assert len(data["summaries"]) == 2  # control and treatment
    assert len(data["comparisons"]) == 1  # control vs treatment

    # Check summary structure
    control_summary = [s for s in data["summaries"] if s["condition_name"] == "control"][0]
    assert control_summary["n"] == 2
    assert "metric_a" in control_summary["metrics"]
    assert control_summary["metrics"]["metric_a"]["mean"] == 10.5


def test_list_experiments_empty_registry():
    """Test listing experiments (may be empty)."""
    response = client.get("/experiments")
    assert response.status_code == 200

    data = response.json()
    assert "experiments" in data
    assert isinstance(data["experiments"], list)


def test_invalid_experiment_request():
    """Test that invalid requests are rejected."""
    invalid_experiment = {
        "name": "test",
        # Missing required fields like 'conditions'
    }

    response = client.post("/experiments/run", json=invalid_experiment)
    assert response.status_code == 422  # Validation error


def test_get_nonexistent_experiment():
    """Test getting a nonexistent experiment."""
    response = client.get("/experiments/nonexistent-id-12345/status")
    assert response.status_code == 404


def test_run_from_yaml():
    """Test running experiment from YAML."""
    yaml_content = """
name: yaml_test
description: Test YAML parsing
base:
  max_ticks: 5
  num_agents: 2
conditions:
  - name: test_condition
    overrides: {}
replicates: 1
metrics:
  - agents_alive_at_end
"""

    response = client.post(
        "/experiments/run-yaml",
        json={"yaml_content": yaml_content},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "completed"
    assert len(data["results"]) == 1


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
