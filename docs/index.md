# cogniarch

**Pluggable cognitive architecture framework for multi-agent simulation and alignment research**

[![PyPI version](https://img.shields.io/pypi/v/cogniarch)](https://pypi.org/project/cogniarch/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## What is cogniarch?

cogniarch is a framework for building multi-agent simulations where each agent runs a **full cognitive pipeline** — not a black-box LLM call, not a payoff matrix lookup. Every decision passes through a transparent **SRIE pipeline** (Sensation → Reflection → Intention → Expression) with pluggable components at each stage, making agent behavior interpretable and experimentally controllable.

**It fills the gap between two extremes:**

- **Opaque neural agents** (black-box LLMs that give you answers but not reasoning)
- **Minimal game-theoretic models** (2×2 payoff matrices that oversimplify human cognition)

cogniarch is **structured enough to study cognition**, yet **flexible enough to swap architectures mid-experiment**.

---

## Why cogniarch exists

Most multi-agent frameworks force you to choose between two bad options:

1. **Black-box LLM agents** — You get emergent behavior, but can't explain *why* agents make specific decisions or control cognitive processes precisely.

2. **Toy game-theory models** — You get mathematical tractability, but agents are just Nash equilibrium calculators with no personality, memory, or culture.

**cogniarch gives you the best of both worlds:**

- **Transparent cognition** — Every decision is traced through sensation → reflection → deliberation → intention → expression
- **Architectural control** — Swap evaluation strategies, deliberation thresholds, and decision policies without rewriting code
- **Research-grade reproducibility** — 56,000+ simulation runs validate the framework's experimental rigor
- **Emergent complexity** — Coalitions, language, culture, and trust networks emerge from simple cognitive primitives

---

## Key Differentiators

### 1. The SRIE Pipeline

Every agent processes each tick through a **five-stage cognitive pipeline**:

```
World State → SENSATION → REFLECTION → DELIBERATION → INTENTION → EXPRESSION → Action
```

Each stage is a **protocol**, meaning you can swap implementations without touching the rest of the system.

[Learn more about SRIE →](concepts/srie-pipeline.md)

### 2. Seven Cognitive Architectures

cogniarch ships with 7 pre-configured architectures that compose different pipeline components:

| Architecture | Description | Use Case |
|-------------|-------------|----------|
| **reactive** | System 1 only, fast reactive decisions | Baseline comparisons |
| **cautious** | Pessimistic evaluation, low deliberation threshold | Risk-averse populations |
| **dual_process** | System 1/2 with threat-based escalation | Realistic human-like cognition |
| **social** | Trust-weighted evaluation, consensus deliberation | Cooperative dynamics |
| **planning** | Multi-tick hierarchical goal pursuit | Long-term strategy studies |
| **metacognitive** | Full System 1/2 with feeling-of-knowing monitoring | Self-awareness research |
| **optimistic** | Best-case evaluation, risk-tolerant | High-exploration scenarios |

[Compare architectures →](concepts/architectures.md)

### 3. Seven Decision Strategies

Strategies implement the **DecisionStrategy protocol** and control how agents form intentions:

- **HardcodedStrategy** — Priority-based rules (eat if hungry, drink if thirsty)
- **PersonalityStrategy** — Trait-biased decisions modulated by 6D personality
- **LLMStrategy** — Delegates to a language model via structured prompts
- **PlanningStrategy** — Multi-tick hierarchical planning with goal decomposition
- **TheoryOfMindStrategy** — Wraps inner strategy with mental-model-based social reasoning
- **MetacognitiveStrategy** — Blends feeling-of-knowing into intention confidence
- **CulturallyModulatedStrategy** — Checks cultural repertoire before falling back to inner strategy

[Explore strategies →](concepts/strategies.md)

---

## Quick Install

```bash
pip install cogniarch
```

From source (development):

```bash
git clone https://github.com/upcomingsimplecoder/cogni.git
cd cogni
pip install -e ".[dev,live]"
```

With development tools and live dashboard:

```bash
pip install cogniarch[dev,live]
```

---

## Quick Example

Run your first simulation in **10 lines of code**:

```python
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine

# Configure simulation
config = SimulationConfig(num_agents=5, max_ticks=200, seed=42)
engine = SimulationEngine(config)
engine.setup_multi_agent()

# Run simulation loop
while not engine.is_over():
    engine.step_all()

# Print results
for agent in engine.agents:
    status = "alive" if agent.alive else f"died at tick {agent.ticks_alive}"
    print(f"{agent.profile.name} ({agent.profile.archetype}): {status}")
```

[Full quickstart guide →](getting-started/quickstart.md)

---

## Plug Your LLM in 5 Minutes

cogniarch supports any OpenAI-compatible LLM endpoint (Ollama, OpenAI, Anthropic, vLLM, LM Studio, etc.):

```bash
# Test with local Ollama
python examples/plug_your_llm.py ollama

# Or OpenAI
python examples/plug_your_llm.py openai --model gpt-4o-mini --api-key sk-...

# Or any custom endpoint
python examples/plug_your_llm.py custom --url http://localhost:8080/v1 --model mymodel
```

**What this does:**
1. ✅ Verifies connection to your LLM
2. 🤖 Spawns 1 LLM-powered agent + 4 personality baselines
3. 🏃 Runs 100-tick survival simulation
4. 📊 Compares LLM vs personality-driven performance

The LLM agent gets full context (needs, visible agents, resources, episodic memory) and responds with structured decisions. You can benchmark any model against the architecture baselines or run multi-model comparisons.

[Full LLM integration guide →](llm-integration.md)

---

## Key Features

- **Trait Evolution** — Personality traits shift based on action outcomes; successful behaviors reinforce associated traits
- **Theory of Mind** — Agents build and update mental models of other agents to predict intentions
- **Emergent Language** — Agents develop shared signal vocabularies through interaction with compositional structure
- **Cultural Transmission** — Learned behaviors spread through observation with adoption dynamics and transmission biases
- **Coalition Formation** — Agents form, maintain, and dissolve alliances based on trust and shared goals
- **Trajectory Recording** — Full SRIE state captured per agent per tick, exportable as JSONL or CSV for post-hoc analysis
- **Batch Experiments** — YAML-defined experiment specs with conditions, replicates, seed ranges, and automated metric collection
- **Live Dashboard** — WebSocket-powered real-time visualization with 5 switchable lenses (requires `cogniarch[live]`)
- **Parquet Export** — Columnar trajectory export with DuckDB integration for large-scale analysis (requires `cogniarch[data]`)

[Explore the live dashboard →](features/dashboard.md)

---

## Validation

cogniarch has been validated across **56,000+ simulation runs** in a comprehensive benchmark study that demonstrates:

- **Architectural differentiation** — Different cognitive architectures produce measurably different population-level outcomes
- **Reproducible emergence** — Coalition formation, language evolution, and cultural transmission emerge reliably across replicates
- **Statistical rigor** — All experimental comparisons validated with Cohen's d effect sizes and 95% confidence intervals

[View benchmark results →](research/benchmarks.md) | [Read key findings →](research/findings.md)

---

## Next Steps

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __Get Started__

    ---

    Install cogniarch and run your first simulation in 5 minutes

    [:octicons-arrow-right-24: Quickstart](getting-started/quickstart.md)

-   :robot:{ .lg .middle } __Plug Your LLM__

    ---

    Integrate any OpenAI-compatible LLM and benchmark against baselines

    [:octicons-arrow-right-24: LLM Integration](llm-integration.md)

-   :material-brain:{ .lg .middle } __Learn Concepts__

    ---

    Understand the SRIE pipeline, architectures, and decision strategies

    [:octicons-arrow-right-24: SRIE Pipeline](concepts/srie-pipeline.md)

-   :material-chart-line:{ .lg .middle } __Run Experiments__

    ---

    Design and execute batch experiments with automated metrics collection

    [:octicons-arrow-right-24: Experiments](research/experiments.md)

-   :material-pencil:{ .lg .middle } __Extend the Framework__

    ---

    Build custom archetypes and decision strategies for your research

    [:octicons-arrow-right-24: Custom Archetypes](extending/custom-archetypes.md)

</div>

---

## License

MIT — Free for research and commercial use
