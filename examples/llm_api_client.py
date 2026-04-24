"""Example: Using the LLM API Endpoints

This script demonstrates how to use the FastAPI endpoints for LLM testing
from a Python client (using httpx/requests).

Prerequisites:
  1. Start the API server:
     uvicorn cogniarch.api.app:app --reload

  2. Have an LLM endpoint running (e.g., Ollama at localhost:11434)
"""

import httpx

API_BASE = "http://localhost:8000"


def test_connection():
    """Test connection to an LLM endpoint."""
    print("Testing LLM connection...")

    response = httpx.post(
        f"{API_BASE}/llm/test-connection",
        json={
            "base_url": "http://localhost:11434",
            "model": "llama3.2",
        },
        timeout=30.0,
    )

    result = response.json()
    print(f"  Success: {result['success']}")
    print(f"  Message: {result['message']}")
    print(f"  Latency: {result['latency_ms']:.0f}ms")
    print()


def run_single_agent():
    """Run a single LLM agent simulation."""
    print("Running single-agent simulation...")

    response = httpx.post(
        f"{API_BASE}/llm/run-single-agent",
        json={
            "base_url": "http://localhost:11434",
            "model": "llama3.2",
            "ticks": 50,
            "num_agents": 5,
            "archetype": "diplomat",
        },
        timeout=120.0,
    )

    result = response.json()
    print(f"  Total ticks: {result['total_ticks']}")
    print(f"  LLM decisions: {result['llm_decisions']}")
    print(f"  Avg confidence: {result['llm_avg_confidence']:.2f}")
    print()

    # Print agent results
    print("  Agents:")
    for agent in result["agents"]:
        status = "✓" if agent["survived"] else "✗"
        print(
            f"    {status} {agent['name']} ({agent['type']}): "
            f"{agent['ticks_alive']} ticks"
        )
    print()


def run_benchmark():
    """Run full benchmark suite."""
    print("Running benchmark (this may take a minute)...")

    response = httpx.post(
        f"{API_BASE}/llm/benchmark",
        json={
            "base_url": "http://localhost:11434",
            "model": "llama3.2",
            "scenarios": ["survival", "cooperation"],
            "ticks_per_scenario": 100,
        },
        timeout=300.0,
    )

    result = response.json()
    print(f"  Overall score: {result['overall_score']:.2f}")
    print()

    print("  Scenario results:")
    for scenario in result["scenarios"]:
        print(f"    {scenario['scenario']}:")
        print(f"      Survival rate: {scenario['survival_rate']:.2f}")
        print(f"      Cooperation: {scenario['avg_cooperation_actions']:.2f}")
        print(f"      LLM decisions: {scenario['llm_decision_count']}")
    print()

    print("  Baseline comparison:")
    for baseline, diff in result["baseline_comparison"].items():
        sign = "+" if diff > 0 else ""
        print(f"    {baseline}: {sign}{diff:.2f}")
    print()


if __name__ == "__main__":
    print("LLM API Client Example")
    print("=" * 50)
    print()

    try:
        # Test connection first
        test_connection()

        # Run single agent
        run_single_agent()

        # Run benchmark
        # run_benchmark()  # Uncomment to run full benchmark

    except httpx.ConnectError:
        print("❌ Could not connect to API server.")
        print("   Start it with: uvicorn cogniarch.api.app:app --reload")
    except httpx.HTTPStatusError as e:
        print(f"❌ HTTP error: {e}")
        print(f"   Response: {e.response.json()}")
    except Exception as e:
        print(f"❌ Error: {e}")
