# Cognitive Architectures

cogniarch ships with **7 pre-configured cognitive architectures** that compose different SRIE pipeline components. Each architecture represents a distinct pattern of perception, evaluation, deliberation, and decision-making.

Architectures enable you to study how **cognitive structure** — not just personality — shapes agent behavior and population-level outcomes.

---

## Architecture Comparison

| Architecture | Evaluation | Deliberation | Description | Use Case |
|-------------|-----------|--------------|-------------|----------|
| **reactive** | Balanced | None | System 1 only. Fast reactive decisions. | Baseline comparisons |
| **cautious** | Pessimistic | Low threshold (0.3) | Worst-case evaluation, escalates early. | Risk-averse populations |
| **optimistic** | Optimistic | None | Best-case evaluation, takes more risks. | High-exploration scenarios |
| **social** | Social | Consensus | Trust-weighted evaluation, group-oriented. | Cooperative dynamics |
| **dual_process** | Balanced | Threshold (0.6) | System 1/2 with threat-based escalation. | Realistic human-like cognition |
| **planning** | Balanced | Threshold (0.5) | Multi-tick hierarchical goal pursuit. | Long-term strategy studies |
| **metacognitive** | Balanced | Threshold (0.6) + FOK | Full System 1/2 with feeling-of-knowing monitoring. | Self-awareness research |

---

## Detailed Descriptions

### Reactive

**Philosophy:** Fast, instinctive responses. No second-guessing.

**Evaluation:** Balanced — neutral affordances (all 0.5), no architectural bias

**Deliberation:** None — System 1 only

**Decision:** Priority-based rules or trait-modulated personality strategy

**When to use:**

- Baseline comparisons (simplest architecture)
- Performance benchmarks (fastest execution)
- Studies where you want personality to dominate (architecture contributes minimally)

**Example configuration:**

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(
    default_architecture="reactive",
    num_agents=10,
    max_ticks=500,
)
```

**CLI:**

```bash
cogniarch --architecture=reactive --agents=10 --ticks=500
```

**Benchmark performance:**

- **Wins:** 4 of 10 scenarios (40% win rate)
- **Strengths:** Survival metrics (avg survival ticks: 196.20)
- **Weaknesses:** Cooperation-heavy scenarios, emergence generation

---

### Cautious

**Philosophy:** Assume the worst, prepare for danger, deliberate early.

**Evaluation:** Pessimistic — low combat/sharing affordances (0.3), +0.2 urgency modifier (more urgent)

**Deliberation:** Threshold = 0.3 (deliberates often, even on mild threats)

**Decision:** Same as reactive, but with pessimistic biases

**When to use:**

- Risk-averse populations
- High-threat environments (scarce resources, aggressive agents)
- Studies on anxiety and over-preparation

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="cautious",
    num_agents=10,
    max_ticks=500,
)
```

**Benchmark performance:**

- **Wins:** 1 of 10 scenarios (10% win rate)
- **Strengths:** Cultural transmission scenarios (emergence event count: 4072.40)
- **Weaknesses:** Baseline survival, cooperation

**Key finding:** Pessimism does not improve survival, but increases cultural emergence.

---

### Optimistic

**Philosophy:** See the best in every situation, take calculated risks.

**Evaluation:** Optimistic — high combat/sharing affordances (0.7), -0.2 urgency modifier (less urgent)

**Deliberation:** None — System 1 only

**Decision:** Same as reactive, but with optimistic biases

**When to use:**

- High-exploration scenarios (large worlds, sparse resources)
- Studying overconfidence and risk-taking
- Cooperative environments where trust is warranted

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="optimistic",
    num_agents=10,
    max_ticks=500,
)
```

**Benchmark performance:**

- **Wins:** 0 of 10 scenarios (0% win rate)
- **Strengths:** None measured in benchmark suite
- **Weaknesses:** All scenarios (optimism is not adaptive in resource-scarce worlds)

**Key finding:** Optimism is maladaptive in most cogniarch scenarios. Use cautiously.

---

### Social

**Philosophy:** Trust the group, seek consensus, cooperate widely.

**Evaluation:** Social — low combat affordance (0.2), high sharing affordance (0.8), trust-weighted threat assessment

**Deliberation:** Consensus — polls trusted neighbors and averages their evaluations

**Decision:** Same as reactive, but with strong prosocial biases

**When to use:**

- Cooperative dynamics studies
- Coalition formation experiments
- Testing social contagion and trust networks

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="social",
    num_agents=10,
    max_ticks=500,
    enable_tom=True,  # Theory of Mind recommended for social architecture
    enable_coalitions=True,
)
```

**Benchmark performance:**

- **Wins:** 1 of 10 scenarios (10% win rate) — cooperation scenario
- **Strengths:** Cooperation events (186.20 vs 14.60 for reactive_aggressive), zero aggression
- **Weaknesses:** Survival in mixed populations (vulnerable to exploitation)

**Key finding:** Social architecture eliminates aggression entirely but requires homogeneous populations to survive.

---

### Dual Process

**Philosophy:** System 1 for routine, System 2 for uncertainty. The best of both worlds.

**Evaluation:** Balanced — neutral affordances

**Deliberation:** Threshold = 0.6 — deliberates on high threat or low opportunity

**Decision:** Same as reactive, but with deliberation override

**When to use:**

- Realistic human-like cognition
- Emergence generation (coalitions, language, culture)
- Studies requiring both fast and slow thinking

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="dual_process",
    num_agents=10,
    max_ticks=1000,
    enable_tom=True,
    enable_coalitions=True,
    enable_language=True,
)
```

**Benchmark performance:**

- **Wins:** 3 of 10 scenarios (30% win rate) — second-best overall
- **Strengths:** Emergence generation (5237.33 events in full-stack scenarios)
- **Weaknesses:** Baseline survival (identical to reactive)

**Key finding:** Dual-process architectures excel at generating emergent complexity without sacrificing survival.

---

### Planning

**Philosophy:** Think multiple ticks ahead. Decompose goals into subgoals.

**Evaluation:** Balanced — neutral affordances

**Deliberation:** Threshold = 0.5 — moderate deliberation

**Decision:** Hierarchical planning strategy — decomposes goals into multi-tick plans

**When to use:**

- Long-term strategy studies
- Goal decomposition research
- Coordination and multi-agent planning

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="planning",
    num_agents=10,
    max_ticks=1000,
    enable_planning=True,  # Required for planning architecture
)
```

**Benchmark performance:**

- **Wins:** 0 of 10 scenarios (0% win rate)
- **Strengths:** None measured (planning overhead outweighs benefits in short simulations)
- **Weaknesses:** All scenarios (planning is expensive)

**Key finding:** Planning is only beneficial in long-horizon scenarios (1000+ ticks). In short scenarios, reactive wins.

---

### Metacognitive

**Philosophy:** Monitor your own cognition. Know what you know.

**Evaluation:** Balanced — neutral affordances

**Deliberation:** Threshold = 0.6 + Feeling-of-Knowing (FOK) monitoring

**Decision:** Same as dual-process, but with metacognitive confidence adjustments

**When to use:**

- Self-awareness research
- Calibration studies (are agents well-calibrated?)
- Metacognition and epistemic humility

**Example configuration:**

```python
config = SimulationConfig(
    default_architecture="metacognitive",
    num_agents=10,
    max_ticks=1000,
    enable_metacognition=True,  # Required for metacognitive architecture
)
```

**Benchmark performance:**

- **Wins:** 0 of 10 scenarios (0% win rate)
- **Strengths:** None measured (metacognition is expensive)
- **Weaknesses:** All scenarios (overhead outweighs benefits)

**Key finding:** Metacognition does not improve survival or emergence in benchmark scenarios. Use for specific metacognition studies only.

---

## When to Use Which Architecture

### For Research Studies

| Research Question | Recommended Architecture |
|-------------------|-------------------------|
| How does personality affect survival? | **reactive** (minimal architectural interference) |
| How do coalitions form? | **social** or **dual_process** |
| What drives cultural transmission? | **cautious** or **dual_process** |
| How do agents plan long-term? | **planning** |
| Are agents well-calibrated? | **metacognitive** |
| What's the simplest emergent language setup? | **dual_process** |

### For Demonstrations

| Goal | Recommended Architecture |
|------|-------------------------|
| Fast demo (< 1 minute) | **reactive** (fastest) |
| Impressive emergence | **dual_process** with `--tom --coalitions --language` |
| Showcase cooperation | **social** with homogeneous archetype mix |
| Showcase conflict | **reactive** with mixed archetypes (include aggressors) |

### For Benchmarking

| Metric | Best Architecture |
|--------|------------------|
| Survival ticks | **reactive** |
| Cooperation events | **social** |
| Emergence event count | **dual_process** |
| Execution speed | **reactive** |

---

## Selecting an Architecture

### Via CLI

```bash
cogniarch --architecture=dual_process
```

### Via Python

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(default_architecture="dual_process")
```

### Per-Agent Architecture

You can assign different architectures to different agents:

```python
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.agents.archetypes import create_agent_profile

engine = SimulationEngine(config)

# Agent 0: reactive
engine.spawn_agent(create_agent_profile("gatherer", architecture="reactive"))

# Agent 1: social
engine.spawn_agent(create_agent_profile("diplomat", architecture="social"))

# Agent 2: dual_process
engine.spawn_agent(create_agent_profile("explorer", architecture="dual_process"))
```

!!! tip "Mixed Architectures"
    Heterogeneous architecture populations enable you to study **architectural diversity** as a variable. For example: "Do dual-process agents outcompete reactive agents in coalitional environments?"

---

## Architecture Rankings (56K Runs)

Based on the comprehensive benchmark study:

| Rank | Architecture | Wins | Win Rate | Notable Strengths |
|------|--------------|------|----------|-------------------|
| 1 | **reactive** | 4 | 40.0% | Survival metrics |
| 2 | **dual_process** | 3 | 30.0% | Emergence generation |
| 3 | **cautious** | 1 | 10.0% | Cultural transmission |
| 3 | **social** | 1 | 10.0% | Cooperation |
| 5 | **optimistic** | 0 | 0.0% | — |
| 5 | **planning** | 0 | 0.0% | — |
| 5 | **metacognitive** | 0 | 0.0% | — |

[View full benchmark results →](../research/benchmarks.md)

---

## Summary

**Key takeaways:**

1. **Reactive wins most scenarios** — Simplicity dominates in resource-scarce worlds
2. **Dual-process excels at emergence** — Complex architectures generate more coalitions, language, and culture
3. **Social is cooperation-specialized** — Eliminates aggression but vulnerable in mixed populations
4. **Complexity has costs** — Planning and metacognition are expensive without clear benefits in short simulations

**Design principle:**

> Start with **reactive** for baselines. Add **dual-process** for emergence. Use **social** for cooperation studies. Avoid **optimistic**, **planning**, and **metacognitive** unless specifically studying those phenomena.

---

## Next Steps

- [Understand Decision Strategies →](strategies.md)
- [Learn about Agent Archetypes →](archetypes.md)
- [Run Architecture Comparison Experiments →](../research/experiments.md)
