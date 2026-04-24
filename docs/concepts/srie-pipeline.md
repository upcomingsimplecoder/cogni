# The SRIE Pipeline

The heart of cogniarch is the **SRIE pipeline** — a five-stage cognitive loop that every agent executes each tick. SRIE stands for **Sensation → Reflection → [Deliberation] → Intention → Expression**.

This pipeline makes agent cognition **transparent**, **modular**, and **experimentally controllable**.

---

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         World State                             │
│  (Agent positions, resources, other agents, messages, terrain)  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │   SENSATION   │  ← What do I perceive?
                      │   (Perceive)  │
                      └───────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │  REFLECTION   │  ← What does it mean?
                      │  (Evaluate)   │
                      └───────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │ DELIBERATION  │  ← Should I think harder? (Optional)
                      │ (System 2)    │
                      └───────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │  INTENTION    │  ← What should I do?
                      │  (Strategy)   │
                      └───────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │  EXPRESSION   │  ← Convert to concrete action
                      │  (Act)        │
                      └───────────────┘
                              │
                              ▼
                      ┌───────────────┐
                      │   Action      │
                      │  (move, eat,  │
                      │   share, etc) │
                      └───────────────┘
```

---

## Stage 1: Sensation

**What it does:** Perceives the visible world state and assembles it into a structured representation.

**Inputs:** Raw world state (grid, agents, resources, messages)

**Outputs:** `Sensation` object

**Protocol:** `PerceptionStrategy`

### Sensation Contents

```python
@dataclass
class Sensation:
    tick: int
    own_needs: dict[str, float]          # hunger, thirst, energy
    own_position: tuple[int, int]
    own_inventory: dict[str, int]
    visible_tiles: list[TileSummary]     # Within vision radius
    visible_agents: list[AgentSummary]   # Nearby agents
    incoming_messages: list[Message]     # Received this tick
    time_of_day: str                     # "day" or "night"
    own_traits: dict[str, float]         # Personality traits
```

**Key behaviors:**

- Vision is limited by **vision radius** (default: 5 tiles)
- Agents can't see through obstacles (walls, mountains)
- Health of other agents is observed as **apparent_health** ("healthy", "injured", "critical")

### Customization

To implement a custom perception strategy:

```python
from cogniarch.awareness.types import Sensation
from cogniarch.agents.agent import Agent
from cogniarch.simulation.world import World

class MyPerceptionStrategy:
    def perceive(self, agent: Agent, world: World, tick: int) -> Sensation:
        # Your custom perception logic
        return Sensation(
            tick=tick,
            own_needs=agent.needs.to_dict(),
            own_position=agent.position,
            # ... fill in remaining fields
        )
```

---

## Stage 2: Reflection

**What it does:** Evaluates the perceived state to extract **meaning** — threat levels, opportunities, and affordances.

**Inputs:** `Sensation`

**Outputs:** `Reflection` object

**Protocol:** `EvaluationStrategy`

### Reflection Contents

```python
@dataclass
class Reflection:
    last_action_succeeded: bool
    need_trends: dict[str, str]                 # "declining" | "stable" | "improving"
    recent_interaction_outcomes: list[InteractionOutcome]
    threat_level: float                         # 0-1
    opportunity_score: float                    # 0-1

    # Situational affordances (architecture-dependent)
    combat_affordance: float                    # 0-1, perceived fight opportunity
    sharing_affordance: float                   # 0-1, perceived sharing opportunity
    social_affordance: float                    # 0-1, perceived socializing opportunity
    rest_affordance: float                      # 0-1, perceived safety to rest
    explore_affordance: float                   # 0-1, perceived exploration value
    urgency_modifier: float                     # -0.3 to +0.3, architecture bias
```

**Key behaviors:**

- **Threat level** is computed from nearby aggressive agents, low resources, and proximity to danger
- **Opportunity score** is computed from available resources, cooperative agents, and safe terrain
- **Affordances** represent the agent's **situational interpretation** of what actions are viable

### Architectural Differences

Different `EvaluationStrategy` implementations compute affordances differently:

| Architecture | combat_affordance | sharing_affordance | urgency_modifier |
|--------------|-------------------|--------------------|------------------|
| **reactive** | Neutral (0.5) | Neutral (0.5) | 0.0 |
| **cautious** | Pessimistic (0.3) | Pessimistic (0.3) | +0.2 (urgent) |
| **optimistic** | Optimistic (0.7) | Optimistic (0.7) | -0.2 (relaxed) |
| **social** | Low (0.2) | High (0.8) | 0.0 |

This is how architectures **bias perception** without hardcoding action preferences.

---

## Stage 3: Deliberation (Optional)

**What it does:** Optional **System 2 slow thinking** that escalates when System 1 is uncertain or threatened.

**Inputs:** `Sensation`, `Reflection`

**Outputs:** Modified `Reflection` (or unchanged if no deliberation)

**Protocol:** `DeliberationStrategy`

### When Deliberation Happens

Deliberation is **threshold-based**:

- **Cautious architecture**: Deliberates if `threat_level > 0.3`
- **Dual-process architecture**: Deliberates if `threat_level > 0.6` or `opportunity_score < 0.3`
- **Social architecture**: Always deliberates via **consensus** (polls trusted neighbors)
- **Reactive architecture**: Never deliberates (System 1 only)

### Deliberation Types

1. **Threshold Escalation**: Re-evaluates the situation with more computational effort
2. **Consensus Seeking**: Polls trusted agents for their evaluations and averages them
3. **Metacognitive Override**: Checks feeling-of-knowing and adjusts confidence

**Example: Social Consensus Deliberation**

```python
def deliberate(self, sensation: Sensation, reflection: Reflection) -> Reflection:
    # Poll trusted neighbors for their threat assessments
    trusted_evals = self._poll_trusted_agents(sensation.visible_agents)

    # Average their threat levels with ours
    avg_threat = sum(e.threat_level for e in trusted_evals) / len(trusted_evals)

    # Adjust reflection
    reflection.threat_level = 0.5 * reflection.threat_level + 0.5 * avg_threat
    return reflection
```

---

## Stage 4: Intention

**What it does:** Selects a **goal** and **action plan** based on the agent's personality, needs, and reflection.

**Inputs:** `Sensation`, `Reflection`

**Outputs:** `Intention` object

**Protocol:** `DecisionStrategy`

### Intention Contents

```python
@dataclass
class Intention:
    primary_goal: str                      # "satisfy_hunger", "explore", "flee", etc.
    target_position: tuple[int, int] | None
    target_agent_id: AgentID | None
    planned_actions: list[str]             # Short-term action sequence (1-5 ticks)
    confidence: float                      # 0-1, how confident in this plan
```

**Key behaviors:**

- Goals are prioritized based on **urgency** (needs × trait weights)
- Personality traits **modulate** goal selection (e.g., high curiosity → explore more)
- Theory of Mind can **override** goals (e.g., "avoid that aggressive agent")

### Decision Strategies

Different `DecisionStrategy` implementations produce different intentions:

| Strategy | How it decides |
|----------|----------------|
| **HardcodedStrategy** | Priority rules: hunger > thirst > energy > explore |
| **PersonalityStrategy** | Trait-weighted scoring: `urgency × trait_weight` |
| **LLMStrategy** | Sends SRIE state to LLM, parses structured response |
| **PlanningStrategy** | Decomposes goals into multi-tick hierarchical plans |
| **TheoryOfMindStrategy** | Wraps inner strategy, adds mental model predictions |

[Learn more about strategies →](strategies.md)

---

## Stage 5: Expression

**What it does:** Converts the **intention** into a **concrete action** the simulation engine can execute.

**Inputs:** `Sensation`, `Reflection`, `Intention`

**Outputs:** `Expression` object

**Protocol:** `DecisionStrategy.express()` (same interface)

### Expression Contents

```python
@dataclass
class Expression:
    action: Action                         # Concrete action object
    message: Message | None                # Optional message to send
    internal_monologue: str                # For debugging/visualization
```

**Key behaviors:**

- Intention goals are mapped to concrete `Action` types: `MoveAction`, `GatherAction`, `ShareAction`, etc.
- If the goal is social, an optional `Message` is attached
- The `internal_monologue` field is used by the dashboard for visualization

### Action Types

| Goal | Action | Description |
|------|--------|-------------|
| `satisfy_hunger` | `GatherAction(resource="food")` | Move to food tile and gather |
| `satisfy_thirst` | `GatherAction(resource="water")` | Move to water tile and gather |
| `rest` | `RestAction()` | Stay in place, recover energy |
| `explore` | `MoveAction(direction)` | Move toward unexplored area |
| `flee` | `MoveAction(direction)` | Move away from threat |
| `share` | `ShareAction(target, resource, amount)` | Give resource to another agent |
| `attack` | `AttackAction(target)` | Attack another agent |

---

## Pluggability

Every stage is a **protocol** (Python's structural typing). This means:

1. **No inheritance required** — Just implement the protocol methods
2. **Swap components independently** — Change evaluation without touching decision logic
3. **Compose architectures** — Mix and match stages to create new architectures

### Example: Custom Architecture

```python
from cogniarch.awareness.perception import BasicPerception
from cogniarch.awareness.evaluation import OptimisticEvaluation
from cogniarch.awareness.deliberation import ThresholdDeliberation
from cogniarch.cognition.strategies import PersonalityStrategy

class MyCustomArchitecture:
    def __init__(self):
        self.perception = BasicPerception()
        self.evaluation = OptimisticEvaluation()       # Risk-tolerant evaluation
        self.deliberation = ThresholdDeliberation(0.7)  # High threshold
        self.strategy = PersonalityStrategy()           # Trait-modulated decisions
```

[Learn how to build custom strategies →](../extending/custom-strategies.md)

---

## SRIE State Capture

The entire SRIE pipeline state is **recorded per agent per tick** when you enable trajectory recording:

```bash
cogniarch --record --output-dir=./data/my_sim
```

Each snapshot includes:

```json
{
  "agent_id": "agent_0",
  "tick": 42,
  "srie": {
    "sensation_summary": {
      "visible_agent_count": 3,
      "visible_resource_tiles": 5,
      "total_resources": 12,
      "message_count": 1
    },
    "reflection": {
      "threat_level": 0.35,
      "opportunity_score": 0.72,
      "combat_affordance": 0.4,
      "sharing_affordance": 0.6
    },
    "intention": {
      "primary_goal": "satisfy_hunger",
      "confidence": 0.85
    }
  }
}
```

This enables **post-hoc analysis** of cognitive trajectories.

---

## Summary

| Stage | Input | Output | Customizable via |
|-------|-------|--------|------------------|
| **Sensation** | World state | `Sensation` | `PerceptionStrategy` |
| **Reflection** | `Sensation` | `Reflection` | `EvaluationStrategy` |
| **Deliberation** | `Sensation`, `Reflection` | `Reflection` | `DeliberationStrategy` |
| **Intention** | `Sensation`, `Reflection` | `Intention` | `DecisionStrategy` |
| **Expression** | `Sensation`, `Reflection`, `Intention` | `Expression` | `DecisionStrategy.express()` |

**Key advantages of SRIE:**

- **Transparent cognition** — Every decision is traceable through the pipeline
- **Architectural modularity** — Swap components without rewriting the system
- **Experimental control** — Isolate variables (e.g., "What if I only change evaluation?")
- **Reproducibility** — Full state capture enables exact replay and analysis

---

## Next Steps

- [Explore the 7 Architectures →](architectures.md)
- [Learn about Decision Strategies →](strategies.md)
- [View the Live Dashboard →](../features/dashboard.md)
