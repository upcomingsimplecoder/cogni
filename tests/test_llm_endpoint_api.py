"""Comprehensive tests for the LLM endpoint API (/llm routes).

Tests all three LLM endpoints:
- POST /llm/test-connection — tests LLM connection
- POST /llm/run-single-agent — runs simulation with 1 LLM agent
- POST /llm/benchmark — runs LLM through benchmark scenarios

Strategy: Mock the OpenAI client and LLMStrategy to avoid real LLM calls.
The simulation engine runs real simulations, only the LLM calls are mocked.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cogniarch.api.app import app
from cogniarch.api.llm_endpoint import (
    BenchmarkScenarioResult,
    _compute_overall_score,
)

# ========== Fixtures ==========


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_openai_response():
    """Mock successful OpenAI API response."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "online"
    return mock_response


@pytest.fixture
def mock_openai_client(mock_openai_response):
    """Mock OpenAI client configured for successful responses."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_openai_response
    return mock_client


@pytest.fixture
def connection_request():
    """Valid connection test request."""
    return {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "api_key": "test-key",
    }


@pytest.fixture
def single_agent_request():
    """Valid single agent simulation request."""
    return {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "api_key": "test-key",
        "ticks": 50,
        "num_agents": 3,
        "archetype": "diplomat",
        "world_size": 12,
        "seed": 42,
    }


@pytest.fixture
def benchmark_request():
    """Valid benchmark request with minimal parameters."""
    return {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "api_key": "test-key",
        "scenarios": ["survival", "cooperation"],
        "ticks_per_scenario": 50,
        "archetype": "diplomat",
        "seed": 42,
    }


# ========== Connection Endpoint Tests ==========


def test_connection_success(client, mock_openai_client, connection_request):
    """Test successful LLM connection returns success=True and latency."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        response = client.post("/llm/test-connection", json=connection_request)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["message"] == "Connection verified"
    assert data["latency_ms"] > 0
    assert data["model_response"] == "online"

    # Verify OpenAI client was called correctly
    mock_openai_class.assert_called_once()
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:11434/v1"
    assert call_kwargs["api_key"] == "test-key"
    assert call_kwargs["timeout"] == 30.0


def test_connection_success_base_url_already_has_v1(client, mock_openai_client):
    """Test connection with base_url that already ends with /v1."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434/v1",
            "model": "llama3",
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    # Should not add another /v1
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:11434/v1"


def test_connection_failure_exception(client, connection_request):
    """Test connection failure due to exception returns success=False."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Connection refused")
        mock_openai_class.return_value = mock_client

        response = client.post("/llm/test-connection", json=connection_request)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert "Connection refused" in data["message"]
    assert data["latency_ms"] == 0.0
    assert data["model_response"] is None


def test_connection_empty_response(client, connection_request):
    """Test connection with empty response returns success=False."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = []  # Empty choices
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        response = client.post("/llm/test-connection", json=connection_request)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "No response from model"
    assert data["latency_ms"] == 0.0


def test_connection_no_content(client, connection_request):
    """Test connection with None message content returns success=False."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None  # No content
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        response = client.post("/llm/test-connection", json=connection_request)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["message"] == "No response from model"


def test_connection_openai_not_installed(client, connection_request):
    """Test connection when OpenAI package not installed returns 500."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.side_effect = ImportError("No module named 'openai'")

        response = client.post("/llm/test-connection", json=connection_request)

    assert response.status_code == 500
    assert "OpenAI package not installed" in response.json()["detail"]


def test_connection_missing_required_fields(client):
    """Test connection request missing required fields returns 422."""
    invalid_request = {
        "base_url": "http://localhost:11434",
        # Missing required 'model' field
    }

    response = client.post("/llm/test-connection", json=invalid_request)
    assert response.status_code == 422


def test_connection_default_api_key(client, mock_openai_client):
    """Test connection with no api_key defaults to empty string."""
    with patch("openai.OpenAI") as mock_openai_class:
        mock_openai_class.return_value = mock_openai_client

        request_data = {
            "base_url": "http://localhost:11434",
            "model": "llama3",
            # No api_key provided
        }

        response = client.post("/llm/test-connection", json=request_data)

    assert response.status_code == 200
    # Should use "not-needed" as default
    call_kwargs = mock_openai_class.call_args[1]
    assert call_kwargs["api_key"] == "not-needed"


# ========== Single Agent Endpoint Tests ==========


@pytest.mark.slow
@pytest.mark.integration
def test_run_single_agent_success(client, single_agent_request):
    """Test successful single agent run without LLM (uses personality fallback)."""
    # Don't mock - let LLMStrategy use its personality fallback
    # This tests the real simulation but without needing an actual LLM
    response = client.post("/llm/run-single-agent", json=single_agent_request)

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert data["total_ticks"] > 0
    assert data["total_ticks"] <= 50  # Should not exceed max_ticks
    assert len(data["agents"]) == 3  # num_agents
    assert data["llm_agent_id"] is not None
    assert isinstance(data["llm_decisions"], int)
    assert isinstance(data["llm_avg_confidence"], float)

    # Verify agents data
    llm_agent_found = False
    personality_agents_found = 0

    for agent in data["agents"]:
        assert "agent_id" in agent
        assert "name" in agent
        assert "archetype" in agent
        assert "type" in agent
        assert "survived" in agent
        assert "ticks_alive" in agent
        assert "final_needs" in agent

        if agent["type"] == "LLM":
            llm_agent_found = True
            assert agent["agent_id"] == data["llm_agent_id"]
        else:
            assert agent["type"] == "Personality"
            personality_agents_found += 1

    assert llm_agent_found, "Should have exactly one LLM agent"
    assert personality_agents_found == 2, "Should have 2 personality agents"


@pytest.mark.slow
@pytest.mark.integration
def test_run_single_agent_default_seed(client):
    """Test single agent run without explicit seed uses random seed."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 2,
        # No seed provided
    }

    response = client.post("/llm/run-single-agent", json=request_data)

    assert response.status_code == 200
    # Should complete without errors even without explicit seed


def test_run_single_agent_validation_ticks_too_low(client):
    """Test single agent with ticks below minimum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 5,  # Below minimum of 10
        "num_agents": 3,
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_validation_ticks_too_high(client):
    """Test single agent with ticks above maximum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 1500,  # Above maximum of 1000
        "num_agents": 3,
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_validation_num_agents_too_low(client):
    """Test single agent with num_agents below minimum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 1,  # Below minimum of 2
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_validation_num_agents_too_high(client):
    """Test single agent with num_agents above maximum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 25,  # Above maximum of 20
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_validation_world_size_too_low(client):
    """Test single agent with world_size below minimum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 3,
        "world_size": 8,  # Below minimum of 10
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


def test_run_single_agent_validation_world_size_too_high(client):
    """Test single agent with world_size above maximum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 3,
        "world_size": 100,  # Above maximum of 64
    }

    response = client.post("/llm/run-single-agent", json=request_data)
    assert response.status_code == 422


@pytest.mark.integration
def test_run_single_agent_defaults(client):
    """Test single agent request uses correct default values."""
    minimal_request = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        # All other fields should use defaults
    }

    response = client.post("/llm/run-single-agent", json=minimal_request)

    assert response.status_code == 200
    data = response.json()

    # Verify defaults were applied
    assert len(data["agents"]) == 5  # default num_agents
    assert data["total_ticks"] <= 100  # default ticks


@pytest.mark.slow
@pytest.mark.integration
def test_run_single_agent_simulation_error(client, single_agent_request):
    """Test single agent handles simulation errors gracefully."""
    # Mock engine.step_all to raise an exception
    with patch(
        "cogniarch.simulation.engine.SimulationEngine.step_all",
        side_effect=RuntimeError("Simulation crashed"),
    ):
        response = client.post("/llm/run-single-agent", json=single_agent_request)

    assert response.status_code == 500
    assert "Simulation error" in response.json()["detail"]
    assert "Simulation crashed" in response.json()["detail"]


@pytest.mark.slow
@pytest.mark.integration
def test_run_single_agent_no_agents_spawned(client, single_agent_request):
    """Test single agent handles case when no agents are spawned."""
    # Mock setup_multi_agent to not spawn any agents
    with (
        patch("cogniarch.simulation.engine.SimulationEngine.setup_multi_agent"),
        patch(
            "cogniarch.simulation.engine.SimulationEngine.agents",
            new_callable=lambda: [],
        ),
    ):
        response = client.post("/llm/run-single-agent", json=single_agent_request)

    assert response.status_code == 500
    assert "Failed to spawn agents" in response.json()["detail"]


# ========== Benchmark Endpoint Tests ==========


@pytest.mark.slow
@pytest.mark.integration
def test_benchmark_success(client, benchmark_request):
    """Test successful benchmark run without real LLM (uses personality fallback)."""
    response = client.post("/llm/benchmark", json=benchmark_request)

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert "scenarios" in data
    assert "overall_score" in data
    assert "baseline_comparison" in data

    # Verify scenarios
    assert len(data["scenarios"]) == 2  # survival, cooperation
    scenario_names = [s["scenario"] for s in data["scenarios"]]
    assert "survival" in scenario_names
    assert "cooperation" in scenario_names

    # Verify each scenario result
    for scenario_result in data["scenarios"]:
        assert "scenario" in scenario_result
        assert "survival_rate" in scenario_result
        assert "avg_cooperation_actions" in scenario_result
        assert "avg_trust_network_density" in scenario_result
        assert "emergence_events" in scenario_result
        assert "llm_decision_count" in scenario_result

        # Values should be within valid ranges
        assert 0.0 <= scenario_result["survival_rate"] <= 1.0
        assert 0.0 <= scenario_result["avg_cooperation_actions"] <= 1.0
        assert 0.0 <= scenario_result["avg_trust_network_density"] <= 1.0
        assert scenario_result["emergence_events"] >= 0
        assert scenario_result["llm_decision_count"] >= 0

    # Verify overall score
    assert isinstance(data["overall_score"], float)
    assert 0.0 <= data["overall_score"] <= 1.0

    # Baseline comparison might be empty if baselines fail
    assert isinstance(data["baseline_comparison"], dict)


@pytest.mark.slow
@pytest.mark.integration
def test_benchmark_all_scenarios(client):
    """Test benchmark with all available scenarios."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "scenarios": ["survival", "cooperation", "trust", "emergence"],
        "ticks_per_scenario": 50,
        "seed": 42,
    }

    response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert len(data["scenarios"]) == 4


def test_benchmark_unknown_scenario(client, benchmark_request):
    """Test benchmark with unknown scenario returns 400."""
    benchmark_request["scenarios"] = ["survival", "fake_scenario"]

    response = client.post("/llm/benchmark", json=benchmark_request)
    assert response.status_code == 400
    assert "Unknown scenario: fake_scenario" in response.json()["detail"]


@pytest.mark.slow
@pytest.mark.integration
def test_benchmark_scenario_overrides(client):
    """Test benchmark with scenario-specific overrides."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "scenarios": ["survival"],
        "ticks_per_scenario": 50,
        "seed": 42,
        "scenario_overrides": {"survival": {"world_size": 12, "num_agents": 4}},
    }

    response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert len(data["scenarios"]) == 1

    # The overrides are applied internally, we can't easily verify them
    # without inspecting the simulation config, but we can verify it runs


@pytest.mark.slow
@pytest.mark.integration
def test_benchmark_partial_scenario_overrides(client):
    """Test benchmark with partial overrides (only world_size)."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "scenarios": ["cooperation"],
        "ticks_per_scenario": 50,
        "seed": 42,
        "scenario_overrides": {"cooperation": {"world_size": 15}},
    }

    response = client.post("/llm/benchmark", json=request_data)

    assert response.status_code == 200


@pytest.mark.integration
def test_benchmark_defaults(client):
    """Test benchmark request uses correct default values."""
    minimal_request = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        # All other fields should use defaults
    }

    response = client.post("/llm/benchmark", json=minimal_request)

    assert response.status_code == 200
    data = response.json()

    # Default scenarios: survival, cooperation, trust
    assert len(data["scenarios"]) == 3
    scenario_names = [s["scenario"] for s in data["scenarios"]]
    assert "survival" in scenario_names
    assert "cooperation" in scenario_names
    assert "trust" in scenario_names


def test_benchmark_validation_ticks_too_low(client):
    """Test benchmark with ticks_per_scenario below minimum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks_per_scenario": 30,  # Below minimum of 50
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


def test_benchmark_validation_ticks_too_high(client):
    """Test benchmark with ticks_per_scenario above maximum returns 422."""
    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks_per_scenario": 600,  # Above maximum of 500
    }

    response = client.post("/llm/benchmark", json=request_data)
    assert response.status_code == 422


@pytest.mark.slow
@pytest.mark.integration
def test_benchmark_simulation_error(client, benchmark_request):
    """Test benchmark handles simulation errors gracefully."""
    with patch(
        "cogniarch.simulation.engine.SimulationEngine.step_all",
        side_effect=RuntimeError("Simulation crashed"),
    ):
        response = client.post("/llm/benchmark", json=benchmark_request)

    assert response.status_code == 500
    assert "Benchmark error" in response.json()["detail"]


# ========== Helper Function Tests ==========


def test_compute_overall_score_multiple_scenarios():
    """Test overall score computation with multiple scenarios."""
    results = [
        BenchmarkScenarioResult(
            scenario="survival",
            survival_rate=0.8,
            avg_cooperation_actions=0.5,
            avg_trust_network_density=0.6,
            emergence_events=3,
            llm_decision_count=10,
        ),
        BenchmarkScenarioResult(
            scenario="cooperation",
            survival_rate=0.6,
            avg_cooperation_actions=0.7,
            avg_trust_network_density=0.4,
            emergence_events=2,
            llm_decision_count=12,
        ),
    ]

    score = _compute_overall_score(results)

    # Manual calculation:
    # Scenario 1: 0.8*0.4 + 0.5*0.3 + 0.6*0.3 = 0.32 + 0.15 + 0.18 = 0.65
    # Scenario 2: 0.6*0.4 + 0.7*0.3 + 0.4*0.3 = 0.24 + 0.21 + 0.12 = 0.57
    # Average: (0.65 + 0.57) / 2 = 0.61
    expected = (0.65 + 0.57) / 2
    assert abs(score - expected) < 0.001


def test_compute_overall_score_single_scenario():
    """Test overall score computation with single scenario."""
    results = [
        BenchmarkScenarioResult(
            scenario="trust",
            survival_rate=1.0,
            avg_cooperation_actions=0.8,
            avg_trust_network_density=0.9,
            emergence_events=5,
            llm_decision_count=15,
        ),
    ]

    score = _compute_overall_score(results)

    # Manual calculation:
    # 1.0*0.4 + 0.8*0.3 + 0.9*0.3 = 0.4 + 0.24 + 0.27 = 0.91
    expected = 1.0 * 0.4 + 0.8 * 0.3 + 0.9 * 0.3
    assert abs(score - expected) < 0.001


def test_compute_overall_score_zero_values():
    """Test overall score computation with all zeros."""
    results = [
        BenchmarkScenarioResult(
            scenario="emergence",
            survival_rate=0.0,
            avg_cooperation_actions=0.0,
            avg_trust_network_density=0.0,
            emergence_events=0,
            llm_decision_count=0,
        ),
    ]

    score = _compute_overall_score(results)
    assert score == 0.0


def test_compute_overall_score_weights():
    """Test overall score uses correct weights (40% survival, 30% coop, 30% trust)."""
    # Create scenario with 1.0 survival, 0.0 cooperation, 0.0 trust
    results = [
        BenchmarkScenarioResult(
            scenario="test",
            survival_rate=1.0,
            avg_cooperation_actions=0.0,
            avg_trust_network_density=0.0,
            emergence_events=0,
            llm_decision_count=0,
        ),
    ]

    score = _compute_overall_score(results)
    assert abs(score - 0.4) < 0.001  # Should be 40% weight on survival

    # Create scenario with 0.0 survival, 1.0 cooperation, 0.0 trust
    results = [
        BenchmarkScenarioResult(
            scenario="test",
            survival_rate=0.0,
            avg_cooperation_actions=1.0,
            avg_trust_network_density=0.0,
            emergence_events=0,
            llm_decision_count=0,
        ),
    ]

    score = _compute_overall_score(results)
    assert abs(score - 0.3) < 0.001  # Should be 30% weight on cooperation

    # Create scenario with 0.0 survival, 0.0 cooperation, 1.0 trust
    results = [
        BenchmarkScenarioResult(
            scenario="test",
            survival_rate=0.0,
            avg_cooperation_actions=0.0,
            avg_trust_network_density=1.0,
            emergence_events=0,
            llm_decision_count=0,
        ),
    ]

    score = _compute_overall_score(results)
    assert abs(score - 0.3) < 0.001  # Should be 30% weight on trust


# ========== Integration Tests ==========


@pytest.mark.integration
@pytest.mark.slow
def test_run_scenario_simulation_direct():
    """Test _run_scenario_simulation helper directly with real simulation."""
    from cogniarch.api.llm_endpoint import _run_scenario_simulation
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(
        world_width=12,
        world_height=12,
        num_agents=2,
        max_ticks=50,
        seed=42,
        llm_strategy_enabled=False,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Run without LLM (awareness_loop=None)
    result = _run_scenario_simulation(
        engine=engine,
        awareness_loop=None,
        scenario="survival",
        num_agents=2,
    )

    # Verify result structure
    assert result.scenario == "survival"
    assert 0.0 <= result.survival_rate <= 1.0
    assert 0.0 <= result.avg_cooperation_actions <= 1.0
    assert 0.0 <= result.avg_trust_network_density <= 1.0
    assert result.emergence_events >= 0
    assert result.llm_decision_count == 0  # No LLM agent


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skip(reason="Requires actual LLM endpoint (Ollama at localhost:11434) - manual test only")
def test_end_to_end_single_agent_minimal():
    """Integration test: run minimal single agent simulation end-to-end."""
    client = TestClient(app)

    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "ticks": 50,
        "num_agents": 2,
        "world_size": 10,
        "seed": 42,
    }

    response = client.post("/llm/run-single-agent", json=request_data)

    # Should complete successfully
    assert response.status_code == 200
    data = response.json()
    assert data["total_ticks"] > 0
    assert len(data["agents"]) == 2


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skip(reason="Requires actual LLM endpoint (Ollama at localhost:11434) - manual test only")
def test_end_to_end_benchmark_minimal():
    """Integration test: run minimal benchmark end-to-end."""
    client = TestClient(app)

    request_data = {
        "base_url": "http://localhost:11434",
        "model": "llama3",
        "scenarios": ["survival"],
        "ticks_per_scenario": 50,
        "seed": 42,
        "scenario_overrides": {"survival": {"world_size": 10, "num_agents": 2}},
    }

    response = client.post("/llm/benchmark", json=request_data)

    # Should complete successfully
    assert response.status_code == 200
    data = response.json()
    assert len(data["scenarios"]) == 1
    assert data["scenarios"][0]["scenario"] == "survival"
    assert isinstance(data["overall_score"], float)


# ========== Model Validation Tests ==========


def test_llm_connection_test_model_validation():
    """Test LLMConnectionTest model validation."""
    from cogniarch.api.llm_endpoint import LLMConnectionTest

    # Valid model
    model = LLMConnectionTest(base_url="http://localhost", model="llama3")
    assert model.base_url == "http://localhost"
    assert model.model == "llama3"
    assert model.api_key == ""  # Default

    # With api_key
    model = LLMConnectionTest(base_url="http://localhost", model="llama3", api_key="secret")
    assert model.api_key == "secret"

    # Missing required field
    with pytest.raises(ValidationError):
        LLMConnectionTest(base_url="http://localhost")  # Missing model


def test_single_agent_request_model_validation():
    """Test SingleAgentRequest model validation."""
    from cogniarch.api.llm_endpoint import SingleAgentRequest

    # Minimal valid request
    model = SingleAgentRequest(base_url="http://localhost", model="llama3")
    assert model.ticks == 100  # Default
    assert model.num_agents == 5  # Default
    assert model.archetype == "diplomat"  # Default
    assert model.world_size == 20  # Default
    assert model.seed is None  # Default

    # With all fields
    model = SingleAgentRequest(
        base_url="http://localhost",
        model="llama3",
        api_key="key",
        ticks=200,
        num_agents=10,
        archetype="warrior",
        world_size=32,
        seed=123,
    )
    assert model.ticks == 200
    assert model.num_agents == 10
    assert model.archetype == "warrior"
    assert model.world_size == 32
    assert model.seed == 123

    # Invalid ticks (below minimum)
    with pytest.raises(ValidationError):
        SingleAgentRequest(base_url="http://localhost", model="llama3", ticks=5)

    # Invalid num_agents (above maximum)
    with pytest.raises(ValidationError):
        SingleAgentRequest(base_url="http://localhost", model="llama3", num_agents=25)


def test_benchmark_request_model_validation():
    """Test BenchmarkRequest model validation."""
    from cogniarch.api.llm_endpoint import BenchmarkRequest

    # Minimal valid request
    model = BenchmarkRequest(base_url="http://localhost", model="llama3")
    assert model.scenarios == ["survival", "cooperation", "trust"]  # Default
    assert model.ticks_per_scenario == 200  # Default
    assert model.archetype == "diplomat"  # Default
    assert model.seed is None  # Default
    assert model.scenario_overrides == {}  # Default

    # With overrides
    model = BenchmarkRequest(
        base_url="http://localhost",
        model="llama3",
        scenarios=["emergence"],
        ticks_per_scenario=300,
        archetype="explorer",
        seed=456,
        scenario_overrides={"emergence": {"world_size": 24, "num_agents": 8}},
    )
    assert model.scenarios == ["emergence"]
    assert model.ticks_per_scenario == 300
    assert model.archetype == "explorer"
    assert model.seed == 456
    assert "emergence" in model.scenario_overrides

    # Invalid ticks_per_scenario
    with pytest.raises(ValidationError):
        BenchmarkRequest(
            base_url="http://localhost",
            model="llama3",
            ticks_per_scenario=600,
        )


def test_scenario_config_model_validation():
    """Test ScenarioConfig model validation."""
    from cogniarch.api.llm_endpoint import ScenarioConfig

    # Empty override
    model = ScenarioConfig()
    assert model.world_size is None
    assert model.num_agents is None

    # Partial override
    model = ScenarioConfig(world_size=16)
    assert model.world_size == 16
    assert model.num_agents is None

    # Full override
    model = ScenarioConfig(world_size=20, num_agents=6)
    assert model.world_size == 20
    assert model.num_agents == 6

    # Invalid world_size
    with pytest.raises(ValidationError):
        ScenarioConfig(world_size=8)  # Below minimum

    # Invalid num_agents
    with pytest.raises(ValidationError):
        ScenarioConfig(num_agents=25)  # Above maximum
