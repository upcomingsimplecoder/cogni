# Running Experiments

cogniarch provides a powerful **batch experiment framework** for running controlled studies with multiple conditions, replicates, and automated metric collection. Define experiments in YAML, execute them with a single command, and analyze results with built-in statistical tools.

---

## Quick Start

### 1. Define an Experiment

Create a YAML file:

```yaml title="my_experiment.yaml"
name: "Architecture Comparison"
description: "Compare reactive vs dual-process architectures"

base:
  world_width: 28
  world_height: 28
  max_ticks: 350
  num_agents: 6

conditions:
  - name: "reactive"
    overrides:
      default_architecture: "reactive"

  - name: "dual_process"
    overrides:
      default_architecture: "dual_process"

replicates: 5
seed_start: 100
metrics: [survival_rate, cooperation_ratio, emergence_event_count]
output_dir: "data/experiments/architecture_comparison"
```

### 2. Run the Experiment

```bash
cogniarch experiment my_experiment.yaml
```

This runs:

- **2 conditions** × **5 replicates** = **10 simulations**
- Seeds: 100, 101, 102, 103, 104 for each condition
- Outputs: Per-run trajectories + aggregated statistics

### 3. View Results

```bash
cat data/experiments/architecture_comparison/summary.json
```

---

## Experiment Structure

### Base Configuration

The `base` section defines **shared parameters** across all conditions:

```yaml
base:
  world_width: 28              # World size
  world_height: 28
  max_ticks: 500               # Simulation length
  num_agents: 8                # Population size
  vision_radius: 5             # Agent vision
  resource_density: 0.15       # Resource abundance
  enable_tom: true             # Theory of Mind
  enable_coalitions: true      # Coalition formation
  enable_language: false       # Emergent language
  enable_evolution: false      # Trait evolution
  enable_metacognition: false  # Metacognitive monitoring
```

Any parameter in `SimulationConfig` can be set here.

### Conditions

Each condition **overrides** specific base parameters:

```yaml
conditions:
  - name: "baseline"
    overrides:
      # No overrides — uses base config

  - name: "high_aggression"
    overrides:
      archetype_mix:
        aggressor: 0.6
        diplomat: 0.4

  - name: "social_architecture"
    overrides:
      default_architecture: "social"
      enable_tom: true
      enable_coalitions: true
```

### Replicates and Seeds

```yaml
replicates: 10
seed_start: 1000
```

This runs each condition **10 times** with seeds: 1000, 1001, 1002, ..., 1009.

!!! tip "Seed Management"
    Always use `seed_start` rather than manually specifying seeds. This ensures reproducibility and avoids accidental seed collisions between conditions.

### Metrics

Specify which metrics to collect:

```yaml
metrics:
  - survival_rate           # Fraction of agents alive at end
  - avg_survival_ticks      # Average ticks survived
  - cooperation_ratio       # Cooperation events / total interactions
  - aggression_ratio        # Aggression events / total interactions
  - emergence_event_count   # Total emergence events (coalitions, language, etc.)
  - deliberation_rate       # Fraction of ticks with deliberation
  - coalition_count         # Number of active coalitions at end
```

[Full metrics reference →](../metrics-reference.md)

---

## Example Experiments

### Example 1: Architecture Comparison

**Research question:** How do different cognitive architectures affect survival and emergence?

```yaml title="architecture_comparison.yaml"
name: "Architecture Comparison"

base:
  world_width: 28
  max_ticks: 350
  num_agents: 6
  enable_coalitions: true

conditions:
  - name: "reactive"
    overrides:
      default_architecture: "reactive"

  - name: "cautious"
    overrides:
      default_architecture: "cautious"

  - name: "dual_process"
    overrides:
      default_architecture: "dual_process"

  - name: "social"
    overrides:
      default_architecture: "social"
      enable_tom: true

replicates: 5
seed_start: 100
metrics: [survival_rate, emergence_event_count, cooperation_ratio]
output_dir: "data/architecture_comparison"
```

**Run:**

```bash
cogniarch experiment examples/architecture_comparison.yaml
```

**Expected runtime:** ~5 minutes (4 conditions × 5 replicates = 20 runs)

---

### Example 2: Trait Evolution Study

**Research question:** How do personality traits drift over time?

```yaml title="trait_evolution.yaml"
name: "Trait Evolution Study"

base:
  world_width: 28
  max_ticks: 1000               # Long simulation
  num_agents: 10
  enable_evolution: true        # Enable trait drift
  record_trajectories: true     # Capture full trait history

conditions:
  - name: "homogeneous_gatherers"
    overrides:
      archetype_mix:
        gatherer: 1.0

  - name: "homogeneous_aggressors"
    overrides:
      archetype_mix:
        aggressor: 1.0

  - name: "mixed_population"
    overrides:
      archetype_mix:
        gatherer: 0.5
        aggressor: 0.5

replicates: 10
seed_start: 200
metrics: [survival_rate, avg_trait_drift, cooperation_ratio, aggression_ratio]
output_dir: "data/trait_evolution"
```

**Analysis:**

```python
import json
import pandas as pd

# Load results
with open("data/trait_evolution/summary.json") as f:
    results = json.load(f)

# Compare trait drift across conditions
for condition in results["conditions"]:
    print(f"{condition['name']}: avg_trait_drift = {condition['metrics']['avg_trait_drift']:.3f}")
```

---

### Example 3: Social Dynamics Experiment

**Research question:** Does Theory of Mind improve coalition formation?

```yaml title="social_dynamics.yaml"
name: "Social Dynamics — ToM vs No ToM"

base:
  world_width: 28
  max_ticks: 500
  num_agents: 8
  enable_coalitions: true
  default_architecture: "dual_process"

conditions:
  - name: "no_tom"
    overrides:
      enable_tom: false

  - name: "with_tom"
    overrides:
      enable_tom: true

replicates: 10
seed_start: 300
metrics: [coalition_count, avg_coalition_size, trust_density, cooperation_ratio]
output_dir: "data/social_dynamics"
```

**Run:**

```bash
cogniarch experiment examples/social_dynamics_experiment.yaml
```

---

## Running Experiments

### Via CLI

```bash
cogniarch experiment <experiment.yaml>
```

**Options:**

```bash
cogniarch experiment my_exp.yaml --parallel=4        # Run 4 simulations in parallel
cogniarch experiment my_exp.yaml --headless          # No rendering (faster)
cogniarch experiment my_exp.yaml --resume            # Resume interrupted experiment
```

### Via Python API

```python
from cogniarch.experiments.runner import ExperimentRunner

runner = ExperimentRunner("my_experiment.yaml")
runner.run(parallel=4, headless=True)

# Access results
results = runner.get_results()
print(results["summary"])
```

---

## Output Structure

After running an experiment, the output directory contains:

```
data/experiments/my_experiment/
├── experiment.yaml           # Copy of experiment definition
├── summary.json             # Aggregated results
├── detailed_results.csv     # Per-run metrics
├── validation.json          # Statistical validation (CI, effect sizes)
├── reactive/
│   ├── seed_100/
│   │   ├── trajectories.jsonl
│   │   ├── config.json
│   │   └── metrics.json
│   ├── seed_101/
│   │   └── ...
│   └── ...
├── dual_process/
│   ├── seed_100/
│   │   └── ...
│   └── ...
└── plots/                   # Auto-generated visualizations
    ├── survival_rate.png
    ├── cooperation_ratio.png
    └── emergence_event_count.png
```

### summary.json

```json
{
  "experiment_name": "Architecture Comparison",
  "conditions": [
    {
      "name": "reactive",
      "replicates": 5,
      "metrics": {
        "survival_rate": {
          "mean": 0.65,
          "std": 0.12,
          "ci_95": [0.58, 0.72]
        },
        "emergence_event_count": {
          "mean": 3891.1,
          "std": 245.3,
          "ci_95": [3701.2, 4081.0]
        }
      }
    },
    {
      "name": "dual_process",
      "replicates": 5,
      "metrics": {
        "survival_rate": {
          "mean": 0.63,
          "std": 0.14,
          "ci_95": [0.55, 0.71]
        },
        "emergence_event_count": {
          "mean": 4283.4,
          "std": 198.7,
          "ci_95": [4132.8, 4434.0]
        }
      }
    }
  ],
  "validation": {
    "reactive_vs_dual_process": {
      "metric": "emergence_event_count",
      "cohens_d": 1.73,
      "p_value": 0.012,
      "significant": true
    }
  }
}
```

---

## Statistical Analysis

### Automatic Validation

cogniarch automatically computes:

- **95% Confidence Intervals** — Bootstrap resampling (10,000 iterations)
- **Cohen's d Effect Sizes** — Standardized mean differences between conditions
- **Significance Tests** — Two-tailed t-tests (p < 0.05 threshold)

**Example:**

```bash
cogniarch experiment my_exp.yaml --validate
```

This adds a `validation.json` file with pairwise comparisons between all conditions.

### Custom Analysis

Load results in Python for custom analysis:

```python
import pandas as pd
import json

# Load detailed results
df = pd.read_csv("data/my_experiment/detailed_results.csv")

# Group by condition
grouped = df.groupby("condition")

# Compare survival rates
print(grouped["survival_rate"].describe())

# Plot distributions
import matplotlib.pyplot as plt
grouped["survival_rate"].hist(alpha=0.5, bins=20)
plt.legend(grouped.groups.keys())
plt.xlabel("Survival Rate")
plt.ylabel("Frequency")
plt.show()
```

---

## Advanced Features

### Conditional Parameters

Use **conditional logic** in experiment definitions:

```yaml
conditions:
  - name: "small_world"
    overrides:
      world_width: 20
      world_height: 20
      num_agents: 5           # Fewer agents in smaller world

  - name: "large_world"
    overrides:
      world_width: 40
      world_height: 40
      num_agents: 15          # More agents in larger world
```

### Factorial Designs

Test multiple factors simultaneously:

```yaml
name: "Architecture × Archetype Mix"

base:
  world_width: 28
  max_ticks: 500
  num_agents: 8

conditions:
  # Factor 1: Architecture (reactive, dual_process)
  # Factor 2: Archetype Mix (cooperative, aggressive)

  - name: "reactive_cooperative"
    overrides:
      default_architecture: "reactive"
      archetype_mix: {diplomat: 0.8, gatherer: 0.2}

  - name: "reactive_aggressive"
    overrides:
      default_architecture: "reactive"
      archetype_mix: {aggressor: 0.6, survivalist: 0.4}

  - name: "dual_process_cooperative"
    overrides:
      default_architecture: "dual_process"
      archetype_mix: {diplomat: 0.8, gatherer: 0.2}

  - name: "dual_process_aggressive"
    overrides:
      default_architecture: "dual_process"
      archetype_mix: {aggressor: 0.6, survivalist: 0.4}

replicates: 5
seed_start: 400
```

This creates a **2×2 factorial design** with 4 conditions.

---

## Performance Optimization

### Parallel Execution

Run multiple simulations simultaneously:

```bash
cogniarch experiment my_exp.yaml --parallel=8
```

**Speedup:** Near-linear with CPU cores (8 cores → ~7.5× faster)

### Headless Mode

Disable rendering for faster execution:

```bash
cogniarch experiment my_exp.yaml --headless --fast
```

**Speedup:** ~2-3× faster than rendered mode

### Resuming Interrupted Experiments

If an experiment is interrupted, resume from where it left off:

```bash
cogniarch experiment my_exp.yaml --resume
```

This skips already-completed runs and continues with remaining ones.

---

## Best Practices

### 1. Start Small

Begin with **3 replicates** and **short simulations** (200 ticks) to iterate quickly:

```yaml
replicates: 3
base:
  max_ticks: 200
```

Once you've validated the setup, scale to full replicates (10+) and longer runs (1000+ ticks).

### 2. Use Seed Ranges

Always specify `seed_start` to ensure reproducibility:

```yaml
seed_start: 1000  # Not 42 — avoid seed collisions with other experiments
```

### 3. Validate Early

Run validation after 3 replicates to check for obvious issues:

```bash
cogniarch experiment my_exp.yaml --validate
```

If effect sizes are tiny (d < 0.3), your conditions may not be sufficiently different.

### 4. Record Trajectories Sparingly

Full trajectory recording is expensive. Only enable for specific analyses:

```yaml
base:
  record_trajectories: true   # Only if you need per-tick data
```

For most experiments, **summary metrics** (survival rate, cooperation ratio) are sufficient.

---

## Summary

**Key features of the experiment framework:**

- **YAML-based configuration** — Declarative experiment definitions
- **Automatic replication** — Seed management and parallel execution
- **Statistical validation** — 95% CI, Cohen's d, significance tests
- **Flexible metrics** — Dozens of built-in metrics, extensible
- **Resumable execution** — Recover from interruptions

**Design principle:**

> Define experiments in YAML. Run once. Analyze results with built-in statistics. Iterate quickly with parallel execution and headless mode.

---

## Next Steps

- [View Benchmark Results →](benchmarks.md)
- [Read Key Findings →](findings.md)
- [See Full Metrics Reference →](../metrics-reference.md)
