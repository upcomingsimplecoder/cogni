"""Example usage of the CogniArch Experiment API.

This script demonstrates how to interact with the API using the requests library.
"""

import time

import requests  # type: ignore[import-untyped]

# API base URL (adjust if running on different host/port)
BASE_URL = "http://localhost:8000"


def example_health_check():
    """Check API health."""
    print("=== Health Check ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def example_run_experiment_sync():
    """Run a simple experiment synchronously."""
    print("=== Run Experiment (Sync) ===")

    experiment = {
        "name": "simple_survival_test",
        "description": "Test basic survival with different agent counts",
        "base": {
            "max_ticks": 100,
            "world_width": 16,
            "world_height": 16,
        },
        "conditions": [
            {
                "name": "3_agents",
                "overrides": {"num_agents": 3},
            },
            {
                "name": "5_agents",
                "overrides": {"num_agents": 5},
            },
        ],
        "replicates": 3,
        "seed_start": 42,
        "metrics": [
            "agents_alive_at_end",
            "avg_survival_ticks",
            "total_cooperation_events",
        ],
    }

    response = requests.post(
        f"{BASE_URL}/experiments/run",
        json=experiment,
        timeout=300,  # 5 minute timeout
    )

    if response.status_code == 200:
        result = response.json()
        print(f"Experiment ID: {result['experiment_id']}")
        print(f"Status: {result['status']}")
        print("\nResults summary:")
        for summary in result["summaries"]:
            print(f"\n  Condition: {summary['condition_name']}")
            print(f"  N: {summary['n']}")
            for metric_name, stats in summary["metrics"].items():
                print(f"    {metric_name}: {stats['mean']:.2f} ± {stats['std']:.2f}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

    print()


def example_run_experiment_async():
    """Run experiment asynchronously and poll for results."""
    print("=== Run Experiment (Async) ===")

    experiment = {
        "name": "async_test",
        "description": "Async experiment example",
        "base": {"max_ticks": 50, "num_agents": 3},
        "conditions": [
            {"name": "baseline", "overrides": {}},
            {"name": "high_energy_decay", "overrides": {"energy_decay": 0.5}},
        ],
        "replicates": 2,
    }

    # Submit experiment
    response = requests.post(f"{BASE_URL}/experiments/run-async", json=experiment)

    if response.status_code != 200:
        print(f"Error submitting: {response.status_code}")
        print(response.text)
        return

    result = response.json()
    experiment_id = result["experiment_id"]
    print(f"Submitted experiment: {experiment_id}")
    print(f"Status: {result['status']}")

    # Poll for completion
    print("\nPolling for completion...")
    while True:
        status_response = requests.get(f"{BASE_URL}/experiments/{experiment_id}/status")
        status_data = status_response.json()

        print(f"  Status: {status_data['status']}", end="")
        if status_data.get("progress"):
            prog = status_data["progress"]
            print(f" - {prog['completed_runs']}/{prog['total_runs']} runs", end="")
        print()

        if status_data["status"] in ["completed", "failed"]:
            break

        time.sleep(1)

    # Get results
    if status_data["status"] == "completed":
        print("\nFetching results...")
        results_response = requests.get(f"{BASE_URL}/experiments/{experiment_id}/results")
        results_data = results_response.json()

        print("\nSummaries:")
        for summary in results_data["summaries"]:
            print(f"  {summary['condition_name']}: {summary['n']} runs")

    print()


def example_run_from_yaml():
    """Run experiment from YAML configuration."""
    print("=== Run from YAML ===")

    yaml_config = """
name: yaml_experiment
description: Experiment defined in YAML
base:
  max_ticks: 75
  num_agents: 4
  world_width: 20
  world_height: 20
conditions:
  - name: baseline
    overrides: {}
  - name: fast_hunger
    overrides:
      hunger_decay: 0.5
replicates: 2
metrics:
  - agents_alive_at_end
  - avg_survival_ticks
"""

    response = requests.post(
        f"{BASE_URL}/experiments/run-yaml",
        json={"yaml_content": yaml_config},
        timeout=300,
    )

    if response.status_code == 200:
        result = response.json()
        print(f"Experiment ID: {result['experiment_id']}")
        print(f"Status: {result['status']}")
        print(f"Conditions: {len(result['summaries'])}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

    print()


def example_list_experiments():
    """List all experiments from registry."""
    print("=== List Experiments ===")

    response = requests.get(f"{BASE_URL}/experiments")

    if response.status_code == 200:
        data = response.json()
        experiments = data["experiments"]
        print(f"Total experiments: {len(experiments)}")

        for exp in experiments[:5]:  # Show first 5
            prov = exp["provenance"]
            print(f"\n  ID: {prov['experiment_id'][:8]}...")
            print(f"  Timestamp: {prov['timestamp']}")
            print(f"  Config: {prov['config_resolved'].get('name', 'N/A')}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

    print()


def example_analyze_custom_results():
    """Analyze custom results."""
    print("=== Analyze Custom Results ===")

    # Example: create some dummy results
    results = [
        {
            "condition_name": "control",
            "replicate": 0,
            "seed": 42,
            "metrics": {"metric_a": 10.5, "metric_b": 20.0},
            "duration_seconds": 1.2,
            "trajectory_path": None,
        },
        {
            "condition_name": "control",
            "replicate": 1,
            "seed": 43,
            "metrics": {"metric_a": 11.0, "metric_b": 19.5},
            "duration_seconds": 1.3,
            "trajectory_path": None,
        },
        {
            "condition_name": "treatment",
            "replicate": 0,
            "seed": 42,
            "metrics": {"metric_a": 15.0, "metric_b": 25.0},
            "duration_seconds": 1.5,
            "trajectory_path": None,
        },
        {
            "condition_name": "treatment",
            "replicate": 1,
            "seed": 43,
            "metrics": {"metric_a": 14.5, "metric_b": 24.5},
            "duration_seconds": 1.4,
            "trajectory_path": None,
        },
    ]

    response = requests.post(
        f"{BASE_URL}/experiments/analyze",
        json={"results": results},
    )

    if response.status_code == 200:
        data = response.json()
        print("Summaries:")
        for summary in data["summaries"]:
            print(f"\n  {summary['condition_name']}:")
            for metric, stats in summary["metrics"].items():
                print(f"    {metric}: {stats['mean']:.2f} ± {stats['std']:.2f}")

        print("\nComparisons:")
        for comp in data["comparisons"]:
            print(
                f"  {comp['condition_b']} vs {comp['condition_a']} "
                f"({comp['metric']}): d={comp['effect_size']:.2f}"
            )
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

    print()


if __name__ == "__main__":
    print("CogniArch Experiment API - Example Usage\n")
    print("Make sure the API server is running:")
    print("  uvicorn cogniarch.api.app:app --reload\n")

    try:
        # Check if server is running
        example_health_check()

        # Uncomment the examples you want to run:

        # example_run_experiment_sync()
        # example_run_experiment_async()
        # example_run_from_yaml()
        # example_list_experiments()
        # example_analyze_custom_results()

        print("\nAll examples completed!")

    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to API server.")
        print("Make sure it's running with: uvicorn cogniarch.api.app:app --reload")
    except Exception as e:
        print(f"ERROR: {e}")
