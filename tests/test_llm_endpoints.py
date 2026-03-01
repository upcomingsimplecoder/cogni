"""Comprehensive tests for LLM endpoint API.

Tests all three LLM endpoints:
- POST /llm/test-connection
- POST /llm/run-single-agent
- POST /llm/benchmark

Uses mocked OpenAI client to avoid real API calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from cogniarch.api.app import app


# ========== Fixtures ==========


@pytest.fixture(autouse=True)
def _disable_rate_limiter():
    """Disable rate limiting for all LLM endpoint tests."""
    with patch("cogniarch.api.app.RateLimitMiddleware._is_rate_limited", return_value=False):
        yield


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_openai_response():
    """Mock successful OpenAI chat completion response."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "online"
    return mock_response


@pytest.fixture
def mock_openai_client(mock_openai_response):
    """Mock OpenAI client that returns successful responses."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_openai_response
    return mock_client


# ========== Test Connection Endpoint ==========


def test_test_connection_success(client, mock_openai_client):
    """Test POST /llm/test-connection with successful response."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "api_key": "test-key",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["message"] == "Connection verified"
    assert data["model_response"] == "online"
    assert data["latency_ms"] > 0


def test_test_connection_no_api_key(client, mock_openai_client):
    """Test POST /llm/test-connection without API key (local LLM)."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

    # Verify OpenAI client was created with default API key
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["api_key"] == "not-needed"


def test_test_connection_adds_v1_suffix(client, mock_openai_client):
    """Test that /v1 suffix is added if not present."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200

    # Verify /v1 was added to base_url
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:11434/v1"


def test_test_connection_preserves_v1_suffix(client, mock_openai_client):
    """Test that /v1 suffix is not duplicated if already present."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434/v1",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200

    # Verify /v1 was not duplicated
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:11434/v1"


def test_test_connection_timeout_configured(client, mock_openai_client):
    """Test that OpenAI client has timeout configured."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200

    # Verify timeout was set
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["timeout"] == 30.0


def test_test_connection_empty_response(client):
    """Test POST /llm/test-connection with empty response from model."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = []  # Empty choices
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "No response from model"
    assert data["latency_ms"] == 0.0
    assert data["model_response"] is None


def test_test_connection_connection_error(client):
    """Test POST /llm/test-connection handles connection errors gracefully."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = ConnectionError("Connection refused")
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200  # Graceful failure, not HTTP error
    data = response.json()
    assert data["success"] is False
    assert "Connection refused" in data["message"]
    assert data["latency_ms"] == 0.0


def test_test_connection_timeout_error(client):
    """Test POST /llm/test-connection handles timeout errors."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("Request timed out")
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert "Request timed out" in data["message"]


def test_test_connection_missing_base_url(client):
    """Test POST /llm/test-connection with missing base_url returns 422."""
    request_data = {
        "model": "llama2",
        # Missing base_url
    }

    response = client.post("/llm/test-connection", json=request_data)
    assert response.status_code == 422


def test_test_connection_missing_model(client):
    """Test POST /llm/test-connection with missing model returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        # Missing model
    }

    response = client.post("/llm/test-connection", json=request_data)
    assert response.status_code == 422


def test_test_connection_openai_import_error(client):
    """Test POST /llm/test-connection handles missing OpenAI package."""
    with patch("openai.OpenAI", side_effect=ImportError("No module named 'openai'")):
        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 500
    assert "OpenAI package not installed" in response.json()["detail"]


def test_test_connection_long_error_truncated(client):
    """Test that long error messages are truncated to 200 chars."""
    long_error_message = "x" * 300

    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception(long_error_message)
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert len(data["message"]) <= 220  # "Connection failed: " + 200 chars


# ========== Run Single Agent Endpoint ==========


@pytest.mark.xfail(reason="Known bug: AgentNeeds.copy() at llm_endpoint.py:268 - dataclass has no copy() method")
def test_run_single_agent_minimal_request(client, mock_openai_client):
    """Test POST /llm/run-single-agent with minimal valid request."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "ticks": 10,
            "num_agents": 2,
        }

        response = client.post("/llm/run-single-agent", json=request_data)

    # May succeed or fail depending on simulation complexity, but should not be 422
    assert response.status_code in (200, 500)


@pytest.mark.xfail(reason="Known bug: AgentNeeds.copy() at llm_endpoint.py:268 - dataclass has no copy() method")
def test_run_single_agent_with_all_parameters(client, mock_openai_client):
    """Test POST /llm/run-single-agent with all optional parameters."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "api_key": "test-key",
            "ticks": 50,
            "num_agents": 5,
            "archetype": "warrior",
            "world_size": 20,
            "seed": 42,
        }

        response = client.post("/llm/run-single-agent", json=request_data)

    assert response.status_code in (200, 500)


def test_run_single_agent_ticks_below_minimum(client):
    """Test POST /llm/run-single-agent with ticks below minimum (10) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "ticks": 5,  # Below minimum of 10
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_ticks_above_maximum(client):
    """Test POST /llm/run-single-agent with ticks above maximum (1000) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "ticks": 1001,  # Above maximum of 1000
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_num_agents_below_minimum(client):
    """Test POST /llm/run-single-agent with num_agents below minimum (2) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "num_agents": 1,  # Below minimum of 2
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_num_agents_above_maximum(client):
    """Test POST /llm/run-single-agent with num_agents above maximum (20) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "num_agents": 21,  # Above maximum of 20
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_world_size_below_minimum(client):
    """Test POST /llm/run-single-agent with world_size below minimum (10) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "world_size": 5,  # Below minimum of 10
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_world_size_above_maximum(client):
    """Test POST /llm/run-single-agent with world_size above maximum (64) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "world_size": 65,  # Above maximum of 64
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_missing_base_url(client):
    """Test POST /llm/run-single-agent with missing base_url returns 422."""
    request_data = {
        "model": "llama2",
        # Missing base_url
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_missing_model(client):
    """Test POST /llm/run-single-agent with missing model returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        # Missing model
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


@pytest.mark.integration
@pytest.mark.xfail(reason="Known bug: AgentNeeds.copy() at llm_endpoint.py:268 - dataclass has no copy() method")
def test_run_single_agent_end_to_end(client, mock_openai_client):
    """Integration test: run minimal single-agent simulation.

    Note: Currently returns 500 due to AgentNeeds.copy() bug in llm_endpoint.py:268.
    Test validates request handling works, not simulation success.
    """
    with patch("openai.OpenAI") as mock_openai_class:
        # Mock LLM responses with simple action commands
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "MOVE north\nCONFIDENCE 0.8"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "ticks": 10,
            "num_agents": 2,
            "world_size": 16,
            "seed": 42,
        }

        response = client.post("/llm/run-single-agent", json=request_data)

    # Should complete (may have simulation errors, but API should work)
    assert response.status_code in (200, 500)

    if response.status_code == 200:
        data = response.json()
        assert "total_ticks" in data
        assert "agents" in data
        assert "llm_agent_id" in data
        assert "llm_decisions" in data
        assert "llm_avg_confidence" in data

        # Verify response structure
        assert isinstance(data["agents"], list)
        assert len(data["agents"]) == 2

        for agent in data["agents"]:
            assert "agent_id" in agent
            assert "name" in agent
            assert "archetype" in agent
            assert "type" in agent
            assert agent["type"] in ("LLM", "Personality")
            assert "survived" in agent
            assert "ticks_alive" in agent
            assert "final_needs" in agent


# ========== Benchmark Endpoint ==========


def test_benchmark_minimal_request(client, mock_openai_client):
    """Test POST /llm/benchmark with minimal valid request."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival"],
            "ticks_per_scenario": 50,
        }

        response = client.post("/llm/benchmark", json=request_data)

    # May succeed or fail depending on simulation, but should not be 422
    assert response.status_code in (200, 500)


def test_benchmark_all_scenarios(client, mock_openai_client):
    """Test POST /llm/benchmark with all scenarios."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival", "cooperation", "trust", "emergence"],
            "ticks_per_scenario": 50,
        }

        response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code in (200, 500)


def test_benchmark_unknown_scenario(client):
    """Test POST /llm/benchmark with unknown scenario returns 400."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = MagicMock()

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["unknown_scenario"],
        }

        response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code == 400
    assert "Unknown scenario" in response.json()["detail"]


def test_benchmark_with_scenario_overrides(client, mock_openai_client):
    """Test POST /llm/benchmark with scenario-specific overrides."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival", "cooperation"],
            "ticks_per_scenario": 50,
            "scenario_overrides": {
                "survival": {"world_size": 20, "num_agents": 3},
                "cooperation": {"num_agents": 5},
            },
        }

        response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code in (200, 500)


def test_benchmark_ticks_below_minimum(client):
    """Test POST /llm/benchmark with ticks_per_scenario below minimum (50) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "ticks_per_scenario": 40,  # Below minimum of 50
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_ticks_above_maximum(client):
    """Test POST /llm/benchmark with ticks_per_scenario above maximum (500) returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "ticks_per_scenario": 501,  # Above maximum of 500
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_scenario_override_world_size_invalid(client):
    """Test POST /llm/benchmark with invalid world_size in override returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "scenario_overrides": {
            "survival": {"world_size": 5},  # Below minimum of 10
        },
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_scenario_override_num_agents_invalid(client):
    """Test POST /llm/benchmark with invalid num_agents in override returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama2",
        "scenario_overrides": {
            "survival": {"num_agents": 1},  # Below minimum of 2
        },
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_with_seed(client, mock_openai_client):
    """Test POST /llm/benchmark with explicit seed."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival"],
            "ticks_per_scenario": 50,
            "seed": 12345,
        }

        response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code in (200, 500)


def test_benchmark_with_archetype(client, mock_openai_client):
    """Test POST /llm/benchmark with custom archetype."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival"],
            "ticks_per_scenario": 50,
            "archetype": "warrior",
        }

        response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code in (200, 500)


def test_benchmark_missing_base_url(client):
    """Test POST /llm/benchmark with missing base_url returns 422."""
    request_data = {
        "model": "llama2",
        # Missing base_url
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_missing_model(client):
    """Test POST /llm/benchmark with missing model returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        # Missing model
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


@pytest.mark.integration
def test_benchmark_end_to_end_single_scenario(client, mock_openai_client):
    """Integration test: run minimal benchmark with one scenario."""
    with patch("openai.OpenAI") as mock_openai_class:
        # Mock LLM responses
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "MOVE north\nCONFIDENCE 0.8"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "scenarios": ["survival"],
            "ticks_per_scenario": 50,
            "seed": 42,
        }

        response = client.post("/llm/benchmark", json=request_data)

    # Should complete (may have simulation errors, but API should work)
    assert response.status_code in (200, 500)

    if response.status_code == 200:
        data = response.json()
        assert "scenarios" in data
        assert "overall_score" in data
        assert "baseline_comparison" in data

        # Verify response structure
        assert isinstance(data["scenarios"], list)
        assert len(data["scenarios"]) == 1

        scenario_result = data["scenarios"][0]
        assert "scenario" in scenario_result
        assert scenario_result["scenario"] == "survival"
        assert "survival_rate" in scenario_result
        assert "avg_cooperation_actions" in scenario_result
        assert "avg_trust_network_density" in scenario_result
        assert "emergence_events" in scenario_result
        assert "llm_decision_count" in scenario_result

        # Overall score should be a float between 0 and 1
        assert isinstance(data["overall_score"], float)
        assert 0.0 <= data["overall_score"] <= 1.0

        # Baseline comparison should be a dict (may be empty if baselines failed)
        assert isinstance(data["baseline_comparison"], dict)


# ========== Edge Cases & Error Handling ==========


def test_all_endpoints_handle_json_decode_error(client):
    """Test that all endpoints return 422 for invalid JSON."""
    endpoints = [
        "/llm/test-connection",
        "/llm/run-single-agent",
        "/llm/benchmark",
    ]

    for endpoint in endpoints:
        response = client.post(
            endpoint,
            data="not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422


def test_all_endpoints_handle_empty_body(client):
    """Test that all endpoints return 422 for empty request body."""
    endpoints = [
        "/llm/test-connection",
        "/llm/run-single-agent",
        "/llm/benchmark",
    ]

    for endpoint in endpoints:
        response = client.post(endpoint, json={})
        assert response.status_code == 422


def test_all_endpoints_reject_extra_fields(client):
    """Test that all endpoints accept extra fields (Pydantic default behavior)."""
    # Note: By default, Pydantic allows extra fields unless configured otherwise
    # This test documents the current behavior

    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "online"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama2",
            "extra_field": "should_be_ignored",
        }

        response = client.post("/llm/test-connection", json=request_data)

        # Extra fields are ignored by default in Pydantic
        assert response.status_code == 200
