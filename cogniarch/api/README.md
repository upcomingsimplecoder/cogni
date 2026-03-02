# CogniArch Experiment API

FastAPI service that wraps the CogniArch experiment runner for HTTP access.

## Quick Start

### 1. Install dependencies

FastAPI and uvicorn are included in the `live` optional dependencies:

```bash
pip install -e ".[live]"
```

### 2. Start the server

```bash
uvicorn cogniarch.api.app:app --reload
```

The API will be available at `http://localhost:8000`.

### 3. View documentation

Interactive API docs are available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Endpoints

### System

- **GET /health** - Health check

### Experiments

- **POST /experiments/run** - Run experiment synchronously (blocks until complete)
- **POST /experiments/run-async** - Submit experiment to run in background
- **POST /experiments/run-yaml** - Run experiment from YAML text
- **GET /experiments/{experiment_id}/status** - Get experiment status
- **GET /experiments/{experiment_id}/results** - Get full results (when completed)

### Registry

- **GET /experiments** - List all experiments from registry
- **GET /experiments/{experiment_id}** - Get experiment details by ID

### Analysis

- **POST /experiments/analyze** - Analyze custom run results

## Usage Examples

### Run a simple experiment (synchronous)

```python
import requests

experiment = {
    "name": "survival_test",
    "description": "Test survival with different agent counts",
    "base": {
        "max_ticks": 100,
        "world_width": 16,
        "world_height": 16,
    },
    "conditions": [
        {"name": "3_agents", "overrides": {"num_agents": 3}},
        {"name": "5_agents", "overrides": {"num_agents": 5}},
    ],
    "replicates": 5,
    "metrics": ["agents_alive_at_end", "avg_survival_ticks"],
}

response = requests.post(
    "http://localhost:8000/experiments/run",
    json=experiment,
    timeout=300,
)

result = response.json()
print(f"Experiment ID: {result['experiment_id']}")
print(f"Status: {result['status']}")

for summary in result['summaries']:
    print(f"\nCondition: {summary['condition_name']}")
    for metric, stats in summary['metrics'].items():
        print(f"  {metric}: {stats['mean']:.2f} ± {stats['std']:.2f}")
```

### Run experiment asynchronously

```python
import requests
import time

# Submit experiment
response = requests.post(
    "http://localhost:8000/experiments/run-async",
    json=experiment,
)

experiment_id = response.json()["experiment_id"]
print(f"Submitted: {experiment_id}")

# Poll for completion
while True:
    status = requests.get(
        f"http://localhost:8000/experiments/{experiment_id}/status"
    ).json()

    print(f"Status: {status['status']}")

    if status['status'] in ['completed', 'failed']:
        break

    time.sleep(2)

# Get results
results = requests.get(
    f"http://localhost:8000/experiments/{experiment_id}/results"
).json()
```

### Run from YAML

```python
yaml_config = """
name: yaml_experiment
description: Experiment from YAML
base:
  max_ticks: 100
  num_agents: 5
conditions:
  - name: baseline
    overrides: {}
  - name: high_decay
    overrides:
      hunger_decay: 0.5
replicates: 5
"""

response = requests.post(
    "http://localhost:8000/experiments/run-yaml",
    json={"yaml_content": yaml_config},
    timeout=300,
)
```

### List all experiments

```python
response = requests.get("http://localhost:8000/experiments")
experiments = response.json()["experiments"]

for exp in experiments:
    prov = exp["provenance"]
    print(f"{prov['experiment_id']}: {prov['timestamp']}")
```

### Analyze custom results

```python
results = [
    {
        "condition_name": "control",
        "replicate": 0,
        "seed": 42,
        "metrics": {"survival": 0.8, "cooperation": 10.0},
        "duration_seconds": 1.5,
    },
    # ... more results
]

response = requests.post(
    "http://localhost:8000/experiments/analyze",
    json={"results": results},
)

analysis = response.json()
```

## Example Script

See `cogniarch/api/example_usage.py` for complete examples:

```bash
python -m cogniarch.api.example_usage
```

## Configuration

### CORS

CORS is enabled for all origins by default (for development). For production, edit `app.py` to restrict origins:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### Server Options

Start with custom host/port:

```bash
uvicorn cogniarch.api.app:app --host 0.0.0.0 --port 8080
```

Start with workers (for production):

```bash
uvicorn cogniarch.api.app:app --workers 4
```

## API Design

### Request/Response Models

All requests and responses use Pydantic models for validation:

- **ExperimentRequest** - Mirrors `ExperimentConfig` structure
- **ExperimentResponse** - Results + summaries + comparisons + provenance
- **RunResultModel** - Single run result
- **ConditionSummaryModel** - Per-condition statistics
- **AnalysisRequest/Response** - Custom analysis

### Background Execution

The `/experiments/run-async` endpoint uses threading for background execution:

- **Thread-safe tracking** - All experiment state updates are protected with locks
- **Progress callbacks** - Real-time progress updates via `/status` endpoint
- **In-memory storage** - Experiment state stored in memory (not persistent across restarts)

For long-running production deployments, consider:
- Using a task queue (Celery, RQ)
- Persistent storage (Redis, database)
- Process-based workers instead of threads

### Registry Integration

The API automatically registers completed experiments in the global registry (`data/experiments/_registry.jsonl`). Use the registry endpoints to:

- List all past experiments
- Find experiments by ID
- Compare experiment configurations

## Architecture

```
cogniarch/api/
├── __init__.py           # Package marker
├── app.py                # FastAPI application with endpoints
├── models.py             # Pydantic request/response models
├── runner_service.py     # Background experiment execution service
├── example_usage.py      # Usage examples
└── README.md             # This file
```

### Key Components

1. **app.py** - FastAPI application
   - Defines all HTTP endpoints
   - Handles request validation
   - Converts between API models and internal types

2. **runner_service.py** - Background runner
   - `RunnerService` - Manages async experiment execution
   - Thread-safe job tracking with locks
   - Progress callbacks for status updates

3. **models.py** - Pydantic models
   - Request models (e.g., `ExperimentRequest`)
   - Response models (e.g., `ExperimentResponse`)
   - Type safety and validation

### Data Flow

```
HTTP Request
    ↓
FastAPI endpoint (validation)
    ↓
RunnerService (threading)
    ↓
ExperimentRunner (existing code)
    ↓
SimulationEngine (existing code)
    ↓
Results collected
    ↓
Analyzer (summaries + comparisons)
    ↓
Response model conversion
    ↓
HTTP Response
```

## Future Enhancements

Potential additions (not yet implemented):

- [x] Authentication/authorization middleware (`APIKeyMiddleware` — set `AUTOCOG_API_KEY`)
- [x] Rate limiting (`RateLimitMiddleware` — configurable via `AUTOCOG_RATE_LIMIT_RPM`)
- [x] WebSocket support for real-time progress (live visualization server)
- [ ] Persistent job queue (Redis/Celery)
- [ ] Result caching
- [ ] Batch experiment submission
- [ ] Experiment templates
- [ ] Export results to different formats
- [ ] Visualization endpoints

## Troubleshooting

**ImportError: No module named 'fastapi'**
```bash
pip install -e ".[live]"
```

**Port already in use**
```bash
uvicorn cogniarch.api.app:app --port 8001
```

**Experiment hanging**
- Check experiment configuration (max_ticks, num_agents)
- Use `/experiments/{id}/status` to monitor progress
- Check server logs for errors

**Results not persisting after restart**
- Background experiments are stored in memory only
- Completed experiments are saved to registry
- Use registry endpoints to access past experiments
