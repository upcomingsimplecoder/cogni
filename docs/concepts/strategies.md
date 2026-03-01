# Decision Strategies

Decision strategies control how agents **form intentions** (Stage 4 of the SRIE pipeline). They implement the `DecisionStrategy` protocol and are pluggable components that can be swapped independently of perception, evaluation, and deliberation.

cogniarch ships with **7 decision strategies** ranging from simple rule-based to LLM-powered to Theory-of-Mind-enabled.

---

## Strategy Overview

| Strategy | Complexity | Description | Use Case |
|----------|-----------|-------------|----------|
| **HardcodedStrategy** | Simple | Priority-based rules | Fast baselines, debugging |
| **PersonalityStrategy** | Medium | Trait-biased scoring | Personality-driven studies |
| **LLMStrategy** | High | Language model decisions | Natural language reasoning |
| **PlanningStrategy** | High | Multi-tick hierarchical plans | Long-term goal pursuit |
| **TheoryOfMindStrategy** | High | Mental model predictions | Social reasoning |
| **MetacognitiveStrategy** | High | Feeling-of-knowing monitoring | Calibration studies |
| **CulturallyModulatedStrategy** | Medium | Cultural repertoire check | Cultural transmission |

---

## DecisionStrategy Protocol

All strategies implement this protocol:

```python
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression

class DecisionStrategy:
    def form_intention(
        self,
        sensation: Sensation,
        reflection: Reflection
    ) -> Intention:
        """Generate an intention based on current state."""
        ...

    def express(
        self,
        sensation: Sensation,
        reflection: Reflection,
        intention: Intention
    ) -> Expression:
        """Convert intention to concrete action."""
        ...
```

You can implement this protocol to create custom strategies without inheriting from any base class.

---

## Strategy Details

### 1. HardcodedStrategy

**Philosophy:** Simple priority rules. No learning, no personality, just survival instincts.

**How it works:**

```python
if hunger > 0.7:
    goal = "satisfy_hunger"
elif thirst > 0.7:
    goal = "satisfy_thirst"
elif energy < 0.3:
    goal = "rest"
elif threat_level > 0.6:
    goal = "flee"
else:
    goal = "explore"
```

**Pros:**

- Fastest execution
- Deterministic (same inputs → same outputs)
- Easy to debug

**Cons:**

- No personality differentiation
- No learning or adaptation
- Boring to watch

**When to use:**

- Quick baselines
- Performance benchmarks
- Debugging cognitive pipeline

**Example:**

```python
from cogniarch.cognition.strategies import HardcodedStrategy
from cogniarch.config import SimulationConfig

config = SimulationConfig(decision_strategy="hardcoded")
```

---

### 2. PersonalityStrategy

**Philosophy:** Personality traits modulate goal urgency. High curiosity → explore more. High aggression → attack more.

**How it works:**

```python
# Compute urgency scores for each goal
urgency_scores = {
    "satisfy_hunger": hunger * (1.0 - risk_tolerance),
    "explore": curiosity * (1.0 - urgency_modifier),
    "share": resource_sharing * opportunity_score,
    "attack": aggression * combat_affordance,
}

# Select highest-urgency goal
primary_goal = max(urgency_scores, key=urgency_scores.get)
```

**Personality traits:**

- **cooperation_tendency** (0-1) — Likelihood to cooperate in prisoner's dilemma
- **curiosity** (0-1) — Drive to explore unknown areas
- **risk_tolerance** (0-1) — Willingness to take risks
- **resource_sharing** (0-1) — Generosity with food/water
- **aggression** (0-1) — Likelihood to attack other agents
- **sociability** (0-1) — Drive to interact with others

**Pros:**

- Agents have distinct personalities
- Emergent behavioral diversity
- Realistic trait-behavior coupling

**Cons:**

- Harder to predict than hardcoded
- Traits can drift over time (if evolution enabled)

**When to use:**

- Personality-driven studies
- Behavioral diversity experiments
- Most realistic simulations

**Example:**

```python
from cogniarch.cognition.strategies import PersonalityStrategy
from cogniarch.config import SimulationConfig

config = SimulationConfig(decision_strategy="personality")
```

This is the **default strategy** in most architectures.

---

### 3. LLMStrategy

**Philosophy:** Delegate decisions to a language model via structured prompts.

**How it works:**

1. Serialize SRIE state to natural language prompt
2. Send to OpenAI-compatible API
3. Parse structured JSON response
4. Convert to `Intention` and `Expression`

**Example prompt:**

```
You are Agent_3, a diplomat archetype.

Current State:
- Hunger: 0.6 (moderate)
- Thirst: 0.4 (low)
- Energy: 0.8 (high)
- Nearby agents: 2 (Agent_1, Agent_5)
- Nearby resources: 3 food tiles, 1 water tile
- Threat level: 0.2 (low)

What do you do?
```

**LLM response (structured JSON):**

```json
{
  "primary_goal": "satisfy_hunger",
  "target_position": [12, 8],
  "reasoning": "Moderate hunger and nearby food tiles. Low threat, so safe to gather.",
  "confidence": 0.85
}
```

**Pros:**

- Natural language reasoning
- Can handle novel situations
- Interesting to watch

**Cons:**

- Slowest execution (API latency)
- Expensive (API costs)
- Non-deterministic

**When to use:**

- Prototyping new behaviors
- Natural language interaction studies
- Small-scale demos (< 5 agents)

**Setup:**

```bash
# Ollama (local, free)
cogniarch --llm --llm-url=http://localhost:11434/v1 --model=llama3.2

# OpenAI (cloud, paid)
export AUTOCOG_LLM_API_KEY="sk-..."
cogniarch --llm --llm-url=https://api.openai.com/v1 --model=gpt-4o
```

[See full LLM setup guide →](../getting-started/cli.md#llm-integration)

---

### 4. PlanningStrategy

**Philosophy:** Think multiple ticks ahead. Decompose high-level goals into subgoals.

**How it works:**

```python
# High-level goal: "Build a safe base"
plan = [
    Step("find_safe_location", ticks=5),
    Step("gather_resources", ticks=10),
    Step("build_shelter", ticks=8),
]

# Each tick: execute current step
current_step = plan[current_step_index]
intention = execute_step(current_step)
```

**Hierarchical planning:**

- **Goals** — High-level objectives (e.g., "survive", "dominate territory")
- **Plans** — Sequences of steps to achieve goals
- **Steps** — Atomic actions with preconditions and effects

**Pros:**

- Long-term coherence
- Can handle complex multi-step tasks
- Agents feel more "intelligent"

**Cons:**

- Expensive (planning overhead)
- Fragile (plans fail when world changes)
- Overkill for short simulations

**When to use:**

- Long-horizon scenarios (1000+ ticks)
- Multi-agent coordination studies
- Goal decomposition research

**Example:**

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(
    default_architecture="planning",
    enable_planning=True,
    max_ticks=1000,
)
```

---

### 5. TheoryOfMindStrategy

**Philosophy:** Model other agents' beliefs and intentions. Predict what they'll do next.

**How it works:**

```python
class TheoryOfMindStrategy:
    def __init__(self, inner_strategy: DecisionStrategy):
        self.inner = inner_strategy
        self.mental_models = {}  # Other agent ID -> MentalModel

    def form_intention(self, sensation, reflection):
        # Run inner strategy
        base_intention = self.inner.form_intention(sensation, reflection)

        # Predict what nearby agents will do
        for agent_summary in sensation.visible_agents:
            model = self.mental_models[agent_summary.agent_id]
            prediction = model.predict_next_action()

            # Override intention if prediction suggests threat
            if prediction.action == "attack" and prediction.target == self.agent_id:
                base_intention.primary_goal = "flee"

        return base_intention
```

**Mental models track:**

- Estimated personality traits
- Interaction history (helped me, attacked me)
- Prediction accuracy (how often model is correct)
- Trust level

**Pros:**

- Strategic social reasoning
- Can anticipate threats
- Realistic human-like cognition

**Cons:**

- Expensive (O(n²) mental models)
- Requires Theory of Mind subsystem
- Complex to debug

**When to use:**

- Social dynamics studies
- Deception and trust experiments
- Coalition formation

**Example:**

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(
    default_architecture="dual_process",
    enable_tom=True,  # Required for Theory of Mind
    num_agents=8,
)
```

---

### 6. MetacognitiveStrategy

**Philosophy:** Monitor your own cognition. Adjust confidence based on feeling-of-knowing (FOK).

**How it works:**

```python
class MetacognitiveStrategy:
    def __init__(self, inner_strategy: DecisionStrategy):
        self.inner = inner_strategy
        self.fok_monitor = FeelingOfKnowingMonitor()

    def form_intention(self, sensation, reflection):
        base_intention = self.inner.form_intention(sensation, reflection)

        # Compute feeling-of-knowing
        fok = self.fok_monitor.compute_fok(sensation, reflection)

        # Adjust confidence
        base_intention.confidence *= fok

        # If FOK is too low, switch to safer goal
        if fok < 0.3:
            base_intention.primary_goal = "explore"  # Safe default

        return base_intention
```

**Feeling-of-knowing (FOK):**

- Metacognitive judgment of confidence
- Based on prediction accuracy, calibration, and situational familiarity
- Ranges from 0 (no idea) to 1 (certain)

**Pros:**

- Agents "know what they know"
- Can detect overconfidence
- Realistic self-awareness

**Cons:**

- Expensive (calibration tracking)
- Requires metacognition subsystem
- Limited benefits in benchmark scenarios

**When to use:**

- Calibration studies
- Epistemic humility research
- Self-awareness experiments

**Example:**

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(
    default_architecture="metacognitive",
    enable_metacognition=True,
)
```

---

### 7. CulturallyModulatedStrategy

**Philosophy:** Check cultural repertoire before deciding. Learn from observed behaviors.

**How it works:**

```python
class CulturallyModulatedStrategy:
    def __init__(self, inner_strategy: DecisionStrategy):
        self.inner = inner_strategy
        self.repertoire = CulturalRepertoire()

    def form_intention(self, sensation, reflection):
        # Check if cultural repertoire has a solution
        cultural_response = self.repertoire.query(sensation, reflection)

        if cultural_response and cultural_response.success_rate > 0.6:
            return cultural_response.intention  # Use learned behavior
        else:
            return self.inner.form_intention(sensation, reflection)  # Fall back
```

**Cultural transmission:**

- Agents observe successful behaviors
- Adopt behaviors with transmission biases (prestige, success rate)
- Cultural variants compete within populations

**Pros:**

- Emergent culture
- Learned behaviors spread
- Realistic cultural evolution

**Cons:**

- Requires cultural transmission subsystem
- Slow to converge
- Can amplify maladaptive behaviors

**When to use:**

- Cultural transmission studies
- Social learning experiments
- Convention emergence

**Example:**

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(
    enable_evolution=True,  # Includes cultural transmission
    num_agents=15,
    max_ticks=1500,
)
```

---

## Composing Strategies

Strategies can **wrap** each other:

```python
# Base strategy
personality = PersonalityStrategy()

# Wrap with Theory of Mind
tom_strategy = TheoryOfMindStrategy(inner_strategy=personality)

# Wrap with Metacognition
metacog_strategy = MetacognitiveStrategy(inner_strategy=tom_strategy)

# Now: metacog → tom → personality
```

This enables **layered cognition** where each wrapper adds a capability.

---

## Creating Custom Strategies

Implement the `DecisionStrategy` protocol:

```python
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression
from cogniarch.simulation.actions import MoveAction, RestAction

class MyCustomStrategy:
    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        # Your logic here
        if reflection.threat_level > 0.8:
            return Intention(
                primary_goal="flee",
                confidence=0.9,
                planned_actions=["move_away"]
            )
        else:
            return Intention(
                primary_goal="explore",
                confidence=0.6,
                planned_actions=["move_random"]
            )

    def express(self, sensation: Sensation, reflection: Reflection, intention: Intention) -> Expression:
        if intention.primary_goal == "flee":
            action = MoveAction(direction="away_from_threat")
        else:
            action = MoveAction(direction="random")

        return Expression(
            action=action,
            internal_monologue=f"Goal: {intention.primary_goal}"
        )
```

[Full guide: Building Custom Strategies →](../extending/custom-strategies.md)

---

## Strategy Selection

### Via Config

```python
from cogniarch.config import SimulationConfig

config = SimulationConfig(decision_strategy="personality")
```

### Per-Agent

```python
from cogniarch.agents.archetypes import create_agent_profile

agent = create_agent_profile("explorer", decision_strategy="planning")
```

---

## Summary

| Strategy | Speed | Complexity | Best For |
|----------|-------|-----------|----------|
| **Hardcoded** | Fastest | Lowest | Baselines, debugging |
| **Personality** | Fast | Low | Most simulations (default) |
| **LLM** | Slowest | Highest | Prototyping, demos |
| **Planning** | Slow | High | Long-horizon scenarios |
| **TheoryOfMind** | Medium | High | Social dynamics |
| **Metacognitive** | Medium | High | Calibration studies |
| **CulturallyModulated** | Medium | Medium | Cultural transmission |

**Design principle:**

> Start with **Personality** for most studies. Add **TheoryOfMind** for social reasoning. Use **LLM** for prototyping. Avoid **Planning** and **Metacognitive** unless specifically needed.

---

## Next Steps

- [Learn about Agent Archetypes →](archetypes.md)
- [Build Custom Strategies →](../extending/custom-strategies.md)
- [Explore the Live Dashboard →](../features/dashboard.md)
