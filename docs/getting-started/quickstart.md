# Quickstart

Get started with cogniarch in 5 minutes. This guide will walk you through installation, running your first simulation, and understanding the output.

---

## Installation

### Basic Installation

Install cogniarch from PyPI:

```bash
pip install cogniarch
```

### With Optional Features

For development, live dashboard, and data export features:

```bash
pip install cogniarch[dev,live,data]
```

**Optional dependency groups:**

- `dev` — Testing tools (pytest, mypy, ruff)
- `live` — Real-time WebSocket dashboard (FastAPI, uvicorn)
- `data` — Parquet export and DuckDB integration (pyarrow, duckdb)
- `hf` — HuggingFace dataset utilities

---

## Your First Simulation

### Option 1: Command Line

The quickest way to run a simulation:

```bash
cogniarch
```

This runs a simulation with **default settings**:

- 5 agents
- 5000 ticks max
- Procedurally generated 28×28 world
- Mixed archetypes (gatherer, explorer, diplomat, aggressor, survivalist)

**Customize with flags:**

```bash
cogniarch --agents=10 --ticks=500 --seed=123
```

[See all CLI options →](cli.md)

### Option 2: Python Code

For programmatic control, use the Python API:

```python title="first_sim.py"
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine

# Configure simulation
config = SimulationConfig(
    world_width=20,
    world_height=20,
    num_agents=5,
    max_ticks=200,
    seed=42,
)

# Initialize engine and spawn agents
engine = SimulationEngine(config)
engine.setup_multi_agent()

print(f"Starting simulation with {engine.registry.count_living} agents")

# Run simulation loop
while not engine.is_over():
    engine.step_all()

# Print results
print(f"\\nSimulation complete at tick {engine.state.tick}")
print(f"Survivors: {engine.registry.count_living}/{config.num_agents}\\n")

for agent in engine.agents:
    status = "alive" if agent.alive else f"died at tick {agent.ticks_alive}"
    print(f"  {agent.profile.name} ({agent.profile.archetype}): {status}")
```

Run it:

```bash
python first_sim.py
```

---

## Understanding the Output

### Terminal Output

When you run a simulation, you'll see:

```
Cogniarch Simulation Started
  World: 20x20
  Agents: 5

Agent Roster:
  - Agent_0 (gatherer)
  - Agent_1 (explorer)
  - Agent_2 (diplomat)
  - Agent_3 (aggressor)
  - Agent_4 (survivalist)

Running simulation...

Simulation complete at tick 200
Survivors: 3/5

Final Report:
  Agent_0 (gatherer): alive
  Agent_1 (explorer): died at tick 87
  Agent_2 (diplomat): alive
  Agent_3 (aggressor): died at tick 143
  Agent_4 (survivalist): alive
```

### What Just Happened?

During the simulation, each agent:

1. **Sensed** their environment (nearby resources, other agents, terrain)
2. **Reflected** on threats and opportunities
3. **Formed intentions** based on their archetype and needs
4. **Took actions** to satisfy needs (hunger, thirst, energy)

Agents died when their **hunger**, **thirst**, or **energy** reached critical levels.

!!! tip "Inspect Agent Cognition"
    To see inside an agent's mind during simulation, access their awareness loop:

    ```python
    agent = engine.agents[0]
    loop = engine.registry.get_awareness_loop(agent.profile.agent_id)

    if loop and loop.last_sensation:
        print(f"Sees {len(loop.last_sensation.visible_agents)} agents nearby")

    if loop and loop.last_reflection:
        print(f"Threat level: {loop.last_reflection.threat_level:.2f}")

    if loop and loop.last_intention:
        print(f"Goal: {loop.last_intention.primary_goal}")
    ```

---

## Next Steps

### Try Different Architectures

Run the same scenario with different cognitive architectures to see how they compare:

```bash
cogniarch --architecture=dual_process --seed=42
cogniarch --architecture=social --seed=42
cogniarch --architecture=cautious --seed=42
```

[Learn about architectures →](../concepts/architectures.md)

### Enable Advanced Features

Run with **Theory of Mind**, **coalitions**, and **trait evolution**:

```bash
cogniarch --tom --coalitions --evolution --ticks=1000
```

### Launch the Live Dashboard

Watch the simulation in real-time with the WebSocket dashboard:

```bash
cogniarch --live --live-port=8001 --agents=8
```

Then open your browser to `http://localhost:8001`

[Explore the dashboard →](../features/dashboard.md)

### Record Trajectories

Capture full SRIE state for post-hoc analysis:

```bash
cogniarch --record --output-dir=./data/my_sim
```

This creates a JSONL file with per-agent, per-tick cognitive state snapshots.

### Run Experiments

Design batch experiments with multiple conditions and replicates:

```bash
cogniarch experiment examples/architecture_comparison.yaml
```

[Learn about experiments →](../research/experiments.md)

---

## Common Patterns

### Reproducible Runs

Always set a `seed` for reproducibility:

```python
config = SimulationConfig(seed=42)
```

Or via CLI:

```bash
cogniarch --seed=42
```

### Custom Archetype Mix

Spawn agents with specific archetype distributions:

```python
from cogniarch.config import SimulationConfig, ArchetypeMix

config = SimulationConfig(
    num_agents=10,
    archetype_mix=ArchetypeMix(
        gatherer=0.3,   # 30% gatherers
        diplomat=0.5,   # 50% diplomats
        aggressor=0.2,  # 20% aggressors
    )
)
```

### Headless Mode

For batch processing, disable rendering:

```bash
cogniarch --headless --fast
```

This runs simulations with no visual output and minimal tick delays.

---

## Troubleshooting

### Simulation Ends Too Quickly

All agents died early? Try:

- **Increase resource density**: `--resource-density=0.8`
- **Reduce agent count**: `--agents=3`
- **Use less aggressive archetypes**: Avoid spawning only aggressors

### Performance Issues

Large simulations running slowly?

- Use `--headless --fast` to disable rendering
- Reduce `--agents` or `--world-width`
- Disable expensive subsystems: don't use `--tom`, `--language`, `--metacognition` unless needed

### Import Errors

Make sure you're using Python 3.12+:

```bash
python --version  # Should be 3.12 or higher
```

---

## Next: Learn the SRIE Pipeline

Now that you've run your first simulation, learn how agents make decisions:

[Understanding the SRIE Pipeline →](../concepts/srie-pipeline.md)
