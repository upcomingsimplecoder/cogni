# CLI Reference

Complete reference for the `cogniarch` command-line interface.

---

## Basic Usage

```bash
cogniarch [OPTIONS]
cogniarch experiment <experiment.yaml>
```

---

## Simulation Options

### Core Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--agents` | int | 5 | Number of agents to spawn |
| `--ticks` | int | 5000 | Maximum simulation ticks |
| `--seed` | int | random | Random seed for reproducibility |
| `--world-width` | int | 28 | World grid width |
| `--world-height` | int | 28 | World grid height |

**Example:**

```bash
cogniarch --agents=10 --ticks=500 --seed=123
```

### Architecture Selection

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--architecture` | str | reactive | Cognitive architecture (see below) |

**Available architectures:**

- `reactive` — Fast System 1 decisions only
- `cautious` — Pessimistic evaluation, low deliberation threshold
- `optimistic` — Best-case evaluation, risk-tolerant
- `social` — Trust-weighted evaluation, consensus deliberation
- `dual_process` — System 1/2 with threat-based escalation
- `planning` — Multi-tick hierarchical goal pursuit
- `metacognitive` — Full System 1/2 with feeling-of-knowing monitoring

**Example:**

```bash
cogniarch --architecture=dual_process --agents=8 --ticks=1000
```

---

## Subsystem Toggles

Enable optional cognitive and social subsystems:

| Flag | Description |
|------|-------------|
| `--tom` | Enable Theory of Mind (mental models of other agents) |
| `--coalitions` | Enable coalition formation and coordination |
| `--evolution` | Enable trait evolution and cultural transmission |
| `--language` | Enable emergent language development |
| `--metacognition` | Enable metacognitive monitoring and control |
| `--planning` | Enable hierarchical planning system |

**Example — Full-stack simulation:**

```bash
cogniarch --tom --coalitions --evolution --language --metacognition
```

!!! warning "Performance Impact"
    Enabling all subsystems increases computational cost. For large populations (15+ agents), consider disabling expensive features like `--tom` and `--language`.

---

## Visualization

### Rendering Options

| Flag | Description |
|------|-------------|
| `--headless` | No visual rendering (faster execution) |
| `--fast` | Minimal tick delay (combines well with `--headless`) |
| `--dashboard` | Generate static dashboard HTML after simulation completes |

**Example — Batch processing mode:**

```bash
cogniarch --headless --fast --agents=20 --ticks=2000
```

### Live Dashboard

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--live` | bool | False | Launch real-time WebSocket dashboard |
| `--live-port` | int | 8001 | WebSocket server port |

**Example:**

```bash
cogniarch --live --live-port=8001 --agents=8 --tom --coalitions --language
```

Then open `http://localhost:8001` in your browser.

[Learn more about the dashboard →](../features/dashboard.md)

---

## Recording & Output

### Trajectory Recording

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--record` | bool | False | Record full SRIE trajectories |
| `--output-dir` | str | `./data` | Output directory for trajectories |
| `--format` | str | jsonl | Export format: `jsonl`, `csv`, or `parquet` |

**Example:**

```bash
cogniarch --record --output-dir=./experiments/run_001 --format=jsonl
```

This creates:

- `./experiments/run_001/trajectories.jsonl` — Full agent snapshots per tick
- `./experiments/run_001/summary.json` — Simulation metadata and final metrics

### Parquet Export

For large-scale analysis with DuckDB:

```bash
cogniarch --record --format=parquet --output-dir=./data/experiment_01
```

Requires `cogniarch[data]`:

```bash
pip install cogniarch[data]
```

---

## LLM Integration

Enable LLM-powered decision-making:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--llm` | bool | False | Use LLM for agent decisions |
| `--llm-url` | str | — | OpenAI-compatible API endpoint |
| `--model` | str | gpt-4o | Model name |

**Example — Local Ollama:**

```bash
cogniarch --llm --llm-url=http://localhost:11434/v1 --model=llama3.2
```

**Example — OpenAI:**

```bash
export AUTOCOG_LLM_API_KEY="sk-..."
cogniarch --llm --llm-url=https://api.openai.com/v1 --model=gpt-4o
```

**Supported providers:**

| Provider | Base URL | Requires API Key? |
|----------|----------|-------------------|
| OpenAI | `https://api.openai.com/v1` | Yes |
| Anthropic | `https://api.anthropic.com/v1` | Yes |
| Ollama | `http://localhost:11434/v1` | No |
| vLLM | `http://localhost:8000/v1` | No |
| LM Studio | `http://localhost:1234/v1` | No |

!!! tip "Local Models"
    For reproducible research, we recommend running local models with Ollama or vLLM to avoid API rate limits and costs.

---

## Environment Variables

All CLI flags can be set via `AUTOCOG_*` environment variables:

```bash
export AUTOCOG_NUM_AGENTS=10
export AUTOCOG_MAX_TICKS=1000
export AUTOCOG_SEED=42
export AUTOCOG_DEFAULT_ARCHITECTURE=dual_process

cogniarch  # Uses environment variables
```

**Common environment variables:**

| Variable | CLI Equivalent | Type |
|----------|----------------|------|
| `AUTOCOG_NUM_AGENTS` | `--agents` | int |
| `AUTOCOG_MAX_TICKS` | `--ticks` | int |
| `AUTOCOG_SEED` | `--seed` | int |
| `AUTOCOG_DEFAULT_ARCHITECTURE` | `--architecture` | str |
| `AUTOCOG_LLM_BASE_URL` | `--llm-url` | str |
| `AUTOCOG_LLM_API_KEY` | — | str |
| `AUTOCOG_LLM_MODEL` | `--model` | str |

!!! tip "`.env` Support"
    cogniarch automatically loads `.env` files in the current directory. Copy `.env.example` to `.env` and customize:

    ```bash
    cp .env.example .env
    ```

---

## Experiment Runner

Run batch experiments defined in YAML:

```bash
cogniarch experiment <experiment.yaml>
```

**Example YAML:**

```yaml title="architecture_comparison.yaml"
name: "Architecture Comparison"
base:
  world_width: 28
  max_ticks: 350
  num_agents: 6

conditions:
  - name: "reactive"
    overrides:
      default_architecture: "reactive"
  - name: "dual_process"
    overrides:
      default_architecture: "dual_process"
  - name: "social"
    overrides:
      default_architecture: "social"

replicates: 5
seed_start: 100
metrics: [survival_rate, cooperation_ratio, deliberation_rate]
output_dir: "data/results"
```

Run it:

```bash
cogniarch experiment examples/architecture_comparison.yaml
```

This runs:

- 3 conditions × 5 replicates = **15 simulations**
- Seeds: 100, 101, 102, 103, 104 for each condition
- Outputs: `data/results/<condition>/<seed>/`

[Learn more about experiments →](../research/experiments.md)

---

## Examples

### Minimal Baseline

Fast 5-agent simulation with no frills:

```bash
cogniarch --agents=5 --ticks=200 --headless --fast
```

### Full-Stack Research Run

All subsystems enabled with recording:

```bash
cogniarch --agents=10 --ticks=1000 --seed=42 \
  --tom --coalitions --evolution --language --metacognition \
  --record --output-dir=./data/full_stack
```

### Live Dashboard Demo

Real-time visualization with 8 agents:

```bash
cogniarch --live --live-port=8001 --agents=8 \
  --tom --coalitions --language --evolution \
  --architecture=dual_process
```

### Reproduce Benchmark Results

Run the exact configuration from the 56K simulation study:

```bash
cogniarch experiment examples/reproduce_paper.yaml
```

---

## Next Steps

- [Understand the SRIE Pipeline →](../concepts/srie-pipeline.md)
- [Compare Cognitive Architectures →](../concepts/architectures.md)
- [Launch the Live Dashboard →](../features/dashboard.md)
