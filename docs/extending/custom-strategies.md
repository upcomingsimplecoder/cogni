# Building Custom Decision Strategies

Decision strategies control how agents **form intentions** (Stage 4 of the SRIE pipeline). By implementing the `DecisionStrategy` protocol, you can create custom decision logic without modifying cogniarch's core code.

This guide shows you how to build strategies ranging from simple rule-based to complex Theory-of-Mind-enabled systems.

---

## The DecisionStrategy Protocol

All strategies implement two methods:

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

!!! info "Protocol = Structural Typing"
    You don't need to inherit from anything. Just implement these two methods and cogniarch will recognize your strategy.

---

## Example 1: Cautious Survivor Strategy

**Goal:** Always prioritize safety. Flee from threats, gather resources cautiously.

```python
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression
from cogniarch.simulation.actions import MoveAction, GatherAction, RestAction
import random

class CautiousSurvivorStrategy:
    """Always prioritizes safety over exploration or social interaction."""

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        # Flee if threat level is above 0.4 (lower threshold than default)
        if reflection.threat_level > 0.4:
            return Intention(
                primary_goal="flee",
                confidence=0.9,
                planned_actions=["move_away_from_threat"]
            )

        # Satisfy urgent needs
        if sensation.own_needs["hunger"] > 0.6:
            return Intention(
                primary_goal="satisfy_hunger",
                confidence=0.8,
                planned_actions=["find_food", "gather"]
            )

        if sensation.own_needs["thirst"] > 0.6:
            return Intention(
                primary_goal="satisfy_thirst",
                confidence=0.8,
                planned_actions=["find_water", "gather"]
            )

        # Rest if energy is low
        if sensation.own_needs["energy"] < 0.4:
            return Intention(
                primary_goal="rest",
                confidence=0.7,
                planned_actions=["rest"]
            )

        # Default: explore cautiously (only if no nearby agents)
        if len(sensation.visible_agents) == 0:
            return Intention(
                primary_goal="explore",
                confidence=0.5,
                planned_actions=["move_randomly"]
            )
        else:
            # Other agents nearby → stay put
            return Intention(
                primary_goal="rest",
                confidence=0.4,
                planned_actions=["rest"]
            )

    def express(self, sensation: Sensation, reflection: Reflection, intention: Intention) -> Expression:
        goal = intention.primary_goal

        if goal == "flee":
            # Move away from nearest threatening agent
            threatening_agents = [
                a for a in sensation.visible_agents
                if a.last_action == "attack"
            ]
            if threatening_agents:
                # Calculate direction away from threat
                threat_pos = threatening_agents[0].position
                own_pos = sensation.own_position
                dx = own_pos[0] - threat_pos[0]
                dy = own_pos[1] - threat_pos[1]
                direction = (dx, dy)
            else:
                direction = (random.randint(-1, 1), random.randint(-1, 1))

            action = MoveAction(direction=direction)

        elif goal == "satisfy_hunger":
            # Find nearest food tile
            food_tiles = [
                t for t in sensation.visible_tiles
                if any(kind == "food" for kind, _ in t.resources)
            ]
            if food_tiles:
                target = food_tiles[0]
                action = GatherAction(target_position=(target.x, target.y), resource_type="food")
            else:
                # No food visible → explore
                action = MoveAction(direction=(random.randint(-1, 1), random.randint(-1, 1)))

        elif goal == "satisfy_thirst":
            water_tiles = [
                t for t in sensation.visible_tiles
                if any(kind == "water" for kind, _ in t.resources)
            ]
            if water_tiles:
                target = water_tiles[0]
                action = GatherAction(target_position=(target.x, target.y), resource_type="water")
            else:
                action = MoveAction(direction=(random.randint(-1, 1), random.randint(-1, 1)))

        elif goal == "rest":
            action = RestAction()

        else:  # explore
            action = MoveAction(direction=(random.randint(-1, 1), random.randint(-1, 1)))

        return Expression(
            action=action,
            internal_monologue=f"Goal: {goal}, Confidence: {intention.confidence:.2f}"
        )
```

### Usage

```python
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.config import SimulationConfig

# Create agent with custom strategy
config = SimulationConfig(num_agents=5)
engine = SimulationEngine(config)

# Replace default strategy with custom one
for agent in engine.agents:
    agent.awareness_loop.strategy = CautiousSurvivorStrategy()

# Run simulation
while not engine.is_over():
    engine.step_all()
```

---

## Example 2: Opportunistic Trader Strategy

**Goal:** Seek mutually beneficial trades. Hoard resources until profitable trade opportunity arises.

```python
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression
from cogniarch.simulation.actions import ShareAction, MoveAction, GatherAction
from cogniarch.communication.protocol import Message

class OpportunisticTraderStrategy:
    """Seeks trade opportunities, values resource accumulation."""

    def __init__(self):
        self.min_inventory = 10  # Don't trade unless inventory > 10

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        # Check if we have excess resources
        total_inventory = sum(sensation.own_inventory.values())

        # If we have excess and see nearby agents, offer trade
        if total_inventory > self.min_inventory and len(sensation.visible_agents) > 0:
            # Find agents with complementary needs
            for agent_summary in sensation.visible_agents:
                # Check if they look hungry/thirsty (heuristic: moved toward resources)
                if agent_summary.last_action == "gather":
                    return Intention(
                        primary_goal="trade",
                        target_agent_id=agent_summary.agent_id,
                        confidence=0.7,
                        planned_actions=["offer_trade"]
                    )

        # Otherwise, prioritize gathering
        if sensation.own_needs["hunger"] > 0.5:
            return Intention(
                primary_goal="satisfy_hunger",
                confidence=0.8,
                planned_actions=["gather_food"]
            )

        # Accumulate resources even if not hungry
        return Intention(
            primary_goal="gather_resources",
            confidence=0.6,
            planned_actions=["gather"]
        )

    def express(self, sensation: Sensation, reflection: Reflection, intention: Intention) -> Expression:
        goal = intention.primary_goal

        if goal == "trade":
            # Offer half of our excess inventory
            total = sum(sensation.own_inventory.values())
            share_amount = (total - self.min_inventory) // 2

            if share_amount > 0:
                # Share most abundant resource
                resource_to_share = max(sensation.own_inventory, key=sensation.own_inventory.get)
                action = ShareAction(
                    target_agent=intention.target_agent_id,
                    resource_type=resource_to_share,
                    amount=share_amount
                )
                message = Message(
                    sender=sensation.own_position,  # Placeholder
                    content=f"trade_offer:{resource_to_share}:{share_amount}",
                    message_type="trade"
                )
            else:
                # No excess → don't trade
                action = GatherAction(target_position=sensation.own_position, resource_type="food")
                message = None
        else:
            # Gather resources
            food_tiles = [t for t in sensation.visible_tiles if any(k == "food" for k, _ in t.resources)]
            if food_tiles:
                target = food_tiles[0]
                action = GatherAction(target_position=(target.x, target.y), resource_type="food")
            else:
                action = MoveAction(direction=(1, 0))  # Move right to explore
            message = None

        return Expression(
            action=action,
            message=message,
            internal_monologue=f"Inventory: {sum(sensation.own_inventory.values())}, Goal: {goal}"
        )
```

---

## Example 3: Wrapper Strategy (Theory of Mind)

**Goal:** Wrap an existing strategy and add Theory of Mind predictions.

```python
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression
from cogniarch.cognition.strategies import PersonalityStrategy

class SimpleTheoryOfMindStrategy:
    """Wraps an inner strategy with basic Theory of Mind reasoning."""

    def __init__(self, inner_strategy: PersonalityStrategy):
        self.inner = inner_strategy
        self.threat_memory = {}  # agent_id -> has_attacked_me

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        # Run inner strategy to get base intention
        base_intention = self.inner.form_intention(sensation, reflection)

        # Override if we detect known threats
        for agent_summary in sensation.visible_agents:
            agent_id = agent_summary.agent_id

            # Remember if this agent attacked us
            if agent_summary.last_action == "attack" and agent_summary.last_action_target == "self":
                self.threat_memory[agent_id] = True

            # If known threat is nearby, flee
            if self.threat_memory.get(agent_id, False):
                return Intention(
                    primary_goal="flee",
                    target_agent_id=agent_id,
                    confidence=0.95,
                    planned_actions=["move_away"]
                )

        # No threats → use base intention
        return base_intention

    def express(self, sensation: Sensation, reflection: Reflection, intention: Intention) -> Expression:
        # Delegate to inner strategy
        return self.inner.express(sensation, reflection, intention)
```

### Usage

```python
# Wrap personality strategy with Theory of Mind
base_strategy = PersonalityStrategy()
tom_strategy = SimpleTheoryOfMindStrategy(inner_strategy=base_strategy)

# Assign to agent
agent.awareness_loop.strategy = tom_strategy
```

---

## Example 4: State Machine Strategy

**Goal:** Use a finite state machine to control behavior.

```python
from enum import Enum
from cogniarch.awareness.types import Sensation, Reflection, Intention, Expression
from cogniarch.simulation.actions import MoveAction, GatherAction, RestAction

class State(Enum):
    EXPLORING = "exploring"
    GATHERING = "gathering"
    RESTING = "resting"
    FLEEING = "fleeing"

class StateMachineStrategy:
    """Behavior controlled by explicit state machine."""

    def __init__(self):
        self.state = State.EXPLORING
        self.ticks_in_state = 0

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        self.ticks_in_state += 1

        # State transitions
        if self.state == State.EXPLORING:
            if reflection.threat_level > 0.6:
                self.state = State.FLEEING
                self.ticks_in_state = 0
            elif sensation.own_needs["hunger"] > 0.7:
                self.state = State.GATHERING
                self.ticks_in_state = 0
            elif self.ticks_in_state > 20:  # Explored for 20 ticks
                self.state = State.RESTING
                self.ticks_in_state = 0

        elif self.state == State.GATHERING:
            if sensation.own_needs["hunger"] < 0.4:
                self.state = State.EXPLORING
                self.ticks_in_state = 0
            elif reflection.threat_level > 0.6:
                self.state = State.FLEEING
                self.ticks_in_state = 0

        elif self.state == State.RESTING:
            if sensation.own_needs["energy"] > 0.7:
                self.state = State.EXPLORING
                self.ticks_in_state = 0
            elif reflection.threat_level > 0.6:
                self.state = State.FLEEING
                self.ticks_in_state = 0

        elif self.state == State.FLEEING:
            if reflection.threat_level < 0.3:
                self.state = State.EXPLORING
                self.ticks_in_state = 0

        # Map state to intention
        if self.state == State.EXPLORING:
            goal = "explore"
        elif self.state == State.GATHERING:
            goal = "satisfy_hunger"
        elif self.state == State.RESTING:
            goal = "rest"
        else:  # FLEEING
            goal = "flee"

        return Intention(
            primary_goal=goal,
            confidence=0.8,
            planned_actions=[f"state_{self.state.value}"]
        )

    def express(self, sensation: Sensation, reflection: Reflection, intention: Intention) -> Expression:
        goal = intention.primary_goal

        if goal == "explore":
            action = MoveAction(direction=(1, 0))
        elif goal == "satisfy_hunger":
            food_tiles = [t for t in sensation.visible_tiles if any(k == "food" for k, _ in t.resources)]
            if food_tiles:
                target = food_tiles[0]
                action = GatherAction(target_position=(target.x, target.y), resource_type="food")
            else:
                action = MoveAction(direction=(0, 1))
        elif goal == "rest":
            action = RestAction()
        else:  # flee
            action = MoveAction(direction=(-1, 0))

        return Expression(
            action=action,
            internal_monologue=f"State: {self.state.value}, Ticks: {self.ticks_in_state}"
        )
```

---

## Best Practices

### 1. Start Simple

Begin with rule-based logic (if-else) before adding complexity:

```python
# Good: Simple, testable
if reflection.threat_level > 0.7:
    goal = "flee"
elif sensation.own_needs["hunger"] > 0.6:
    goal = "satisfy_hunger"
else:
    goal = "explore"

# Bad: Premature optimization
goal = self.neural_network.predict(sensation, reflection)
```

### 2. Use Type Hints

Type hints make your code self-documenting:

```python
def form_intention(
    self,
    sensation: Sensation,
    reflection: Reflection
) -> Intention:
    ...
```

### 3. Handle Edge Cases

Always check for empty lists before accessing:

```python
# Good
if sensation.visible_agents:
    nearest = sensation.visible_agents[0]
else:
    nearest = None

# Bad
nearest = sensation.visible_agents[0]  # May crash if list is empty
```

### 4. Test in Isolation

Test your strategy with a single agent first:

```python
config = SimulationConfig(num_agents=1, max_ticks=100)
engine = SimulationEngine(config)
engine.agents[0].awareness_loop.strategy = MyCustomStrategy()
engine.run()
```

### 5. Use Internal Monologue

The `internal_monologue` field helps debugging:

```python
return Expression(
    action=action,
    internal_monologue=f"Threat: {reflection.threat_level:.2f}, Hunger: {sensation.own_needs['hunger']:.2f}"
)
```

View it in the live dashboard or trajectory logs.

---

## Common Patterns

### Pattern 1: Weighted Urgency Scoring

Compute urgency scores for each goal and select the highest:

```python
def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
    urgency = {
        "flee": reflection.threat_level * 2.0,
        "satisfy_hunger": sensation.own_needs["hunger"] * 1.5,
        "satisfy_thirst": sensation.own_needs["thirst"] * 1.5,
        "rest": (1.0 - sensation.own_needs["energy"]) * 1.0,
        "explore": 0.3,  # Baseline
    }

    primary_goal = max(urgency, key=urgency.get)
    confidence = urgency[primary_goal]

    return Intention(
        primary_goal=primary_goal,
        confidence=min(confidence, 1.0),
        planned_actions=[primary_goal]
    )
```

### Pattern 2: Conditional Cooperation

Cooperate only with agents who have cooperated with you:

```python
def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
    # Check interaction history
    cooperators = [
        outcome.other_agent_id
        for outcome in reflection.recent_interaction_outcomes
        if outcome.was_positive and outcome.interaction_type == "shared_resource"
    ]

    # If we see a cooperator, share with them
    for agent in sensation.visible_agents:
        if agent.agent_id in cooperators:
            return Intention(
                primary_goal="share",
                target_agent_id=agent.agent_id,
                confidence=0.8
            )

    # Otherwise, selfish goals
    return Intention(primary_goal="satisfy_hunger", confidence=0.6)
```

### Pattern 3: Goal Chaining

Plan multi-tick sequences:

```python
def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
    # Multi-tick plan: find food, gather, return to base, rest
    plan = ["find_food", "gather", "return_to_base", "rest"]

    return Intention(
        primary_goal=plan[0],
        planned_actions=plan,
        confidence=0.7
    )
```

---

## Integration with cogniarch

### Register as Global Strategy

Make your strategy available via config:

```python
from cogniarch.cognition import STRATEGIES

STRATEGIES["cautious_survivor"] = CautiousSurvivorStrategy
```

Then use it:

```python
config = SimulationConfig(decision_strategy="cautious_survivor")
```

### Per-Agent Assignment

Assign different strategies to different agents:

```python
engine = SimulationEngine(config)

agent_0 = engine.agents[0]
agent_0.awareness_loop.strategy = CautiousSurvivorStrategy()

agent_1 = engine.agents[1]
agent_1.awareness_loop.strategy = OpportunisticTraderStrategy()
```

---

## Summary

**Key steps:**

1. **Implement two methods** — `form_intention()` and `express()`
2. **Start simple** — Rule-based logic before complex ML
3. **Test in isolation** — Single agent, short simulation
4. **Use internal monologue** — Debugging and visualization
5. **Handle edge cases** — Check for empty lists, None values

**Common patterns:**

- **Weighted urgency scoring** — Compute scores, select max
- **Conditional cooperation** — Track history, reciprocate
- **State machines** — Explicit states with transitions
- **Wrapper strategies** — Add capabilities to existing strategies

**Avoid:**

- Accessing lists without checking length
- Complex logic without testing
- Strategies without clear decision rules

---

## Next Steps

- [Create Custom Archetypes →](custom-archetypes.md)
- [Learn about Decision Strategies →](../concepts/strategies.md)
- [Run Experiments →](../research/experiments.md)
