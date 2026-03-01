# Creating Custom Archetypes

Archetypes define agent **personality profiles** through six continuous traits. While cogniarch ships with 5 built-in archetypes, you can create custom ones to explore new behavioral patterns and research questions.

---

## Quick Start

### 1. Define Trait Values

Create a dictionary with the six core traits:

```python
from cogniarch.agents.identity import PersonalityTraits

scientist_traits = PersonalityTraits(
    cooperation_tendency=0.7,    # Collaborative
    curiosity=0.85,              # Highly curious
    risk_tolerance=0.6,          # Moderately risk-tolerant
    resource_sharing=0.6,        # Shares findings
    aggression=0.15,             # Low aggression
    sociability=0.6,             # Moderately social
)
```

### 2. Register the Archetype

Add it to the global archetype registry:

```python
from cogniarch.agents.archetypes import ARCHETYPES

ARCHETYPES["scientist"] = {
    "description": "Explores methodically, shares discoveries",
    "traits": scientist_traits,
    "color": "blue",        # Hex color or CSS name
    "symbol": "Sc",         # 2-character symbol for rendering
}
```

### 3. Use It

```python
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.agents.archetypes import create_agent_profile
from cogniarch.config import SimulationConfig

config = SimulationConfig(num_agents=10)
engine = SimulationEngine(config)

# Spawn a scientist agent
profile = create_agent_profile(archetype="scientist")
engine.spawn_agent(profile)
```

Or via archetype mix:

```python
from cogniarch.config import SimulationConfig, ArchetypeMix

config = SimulationConfig(
    num_agents=10,
    archetype_mix=ArchetypeMix(
        scientist=0.5,      # 50% scientists
        diplomat=0.3,       # 30% diplomats
        gatherer=0.2,       # 20% gatherers
    )
)
```

---

## The Six Trait Dimensions

Each trait ranges from **0.0 to 1.0**:

| Trait | Low (0.0) | Medium (0.5) | High (1.0) |
|-------|-----------|--------------|------------|
| **cooperation_tendency** | Always defect | Tit-for-tat | Always cooperate |
| **curiosity** | Stay near spawn | Explore moderately | Roam entire map |
| **risk_tolerance** | Extremely cautious | Balanced | Reckless |
| **resource_sharing** | Hoard everything | Share occasionally | Share freely |
| **aggression** | Never attack | Defensive only | Attack frequently |
| **sociability** | Solitary | Moderately social | Highly social |

!!! tip "Trait Interactions"
    Traits interact in non-obvious ways. For example, high **curiosity + low risk_tolerance** creates cautious explorers who discover areas but flee from threats. High **aggression + high sociability** creates territorial agents who defend their social group.

---

## Example Archetypes

### Example 1: The Scientist

**Concept:** Explores methodically, shares discoveries, collaborates widely.

```python
from cogniarch.agents.archetypes import ARCHETYPES
from cogniarch.agents.identity import PersonalityTraits

ARCHETYPES["scientist"] = {
    "description": "Methodical explorer who shares discoveries",
    "traits": PersonalityTraits(
        cooperation_tendency=0.7,   # Collaborates on research
        curiosity=0.85,             # Drives exploration
        risk_tolerance=0.6,         # Takes calculated risks
        resource_sharing=0.6,       # Shares findings
        aggression=0.15,            # Avoids conflict
        sociability=0.6,            # Engages with peers
    ),
    "color": "blue",
    "symbol": "Sc",
}
```

**Behavioral pattern:**

- Explores aggressively (high curiosity)
- Shares discoveries with others (high sharing + sociability)
- Rarely attacks (low aggression)
- Forms research coalitions (cooperation + sociability)

**Research questions:**

- Do scientists accelerate knowledge spread?
- How do they interact with aggressors?
- Do they form larger coalitions than diplomats?

---

### Example 2: The Trader

**Concept:** Seeks mutually beneficial exchanges, avoids violence, hoards strategically.

```python
ARCHETYPES["trader"] = {
    "description": "Seeks trade opportunities, values exchange",
    "traits": PersonalityTraits(
        cooperation_tendency=0.6,   # Conditional cooperation
        curiosity=0.4,              # Explores for trade routes
        risk_tolerance=0.5,         # Balanced risk
        resource_sharing=0.3,       # Only shares via trade
        aggression=0.1,             # Avoids conflict (bad for business)
        sociability=0.8,            # Highly social for trade
    ),
    "color": "gold",
    "symbol": "Tr",
}
```

**Behavioral pattern:**

- High sociability drives interaction
- Low sharing means resources are hoarded (only shared in explicit trades)
- Low aggression avoids destroying trade relationships
- Moderate cooperation (conditional on reciprocity)

**Research questions:**

- Do traders create denser trust networks?
- How do they perform in resource-scarce environments?
- Can traders stabilize mixed populations?

---

### Example 3: The Guardian

**Concept:** Protects others, defends territory, rarely initiates aggression but retaliates strongly.

```python
ARCHETYPES["guardian"] = {
    "description": "Protects allies, defends territory",
    "traits": PersonalityTraits(
        cooperation_tendency=0.8,   # Protects cooperators
        curiosity=0.2,              # Stays near territory
        risk_tolerance=0.7,         # Willing to fight
        resource_sharing=0.7,       # Shares with allies
        aggression=0.4,             # Defensive, not offensive
        sociability=0.7,            # Bonds with protected agents
    ),
    "color": "darkgreen",
    "symbol": "Gd",
}
```

**Behavioral pattern:**

- Low curiosity keeps guardian near allies (doesn't wander)
- High cooperation + sharing creates strong alliances
- Moderate aggression used defensively (retaliates when allies attacked)
- High sociability forms tight-knit groups

**Research questions:**

- Do guardians improve survival of low-aggression agents?
- Can guardians counter aggressive monocultures?
- How large are guardian-protected coalitions?

---

### Example 4: The Hermit

**Concept:** Solitary, self-sufficient, avoids all interaction.

```python
ARCHETYPES["hermit"] = {
    "description": "Solitary survivor, avoids all interaction",
    "traits": PersonalityTraits(
        cooperation_tendency=0.2,   # Rarely cooperates
        curiosity=0.4,              # Explores to find isolation
        risk_tolerance=0.3,         # Risk-averse
        resource_sharing=0.0,       # Never shares
        aggression=0.05,            # Avoids conflict
        sociability=0.1,            # Highly solitary
    ),
    "color": "gray",
    "symbol": "Hm",
}
```

**Behavioral pattern:**

- Very low sociability → avoids other agents
- Low cooperation + sharing → self-sufficient
- Low aggression → flees from threats
- Moderate curiosity → explores to find empty areas

**Research questions:**

- How do hermits perform in dense populations?
- Do they survive longer than social agents?
- Can hermit strategies spread via cultural transmission?

---

### Example 5: The Opportunist

**Concept:** Exploits others, switches strategies based on context, high adaptation.

```python
ARCHETYPES["opportunist"] = {
    "description": "Adapts strategy based on context, exploits weaknesses",
    "traits": PersonalityTraits(
        cooperation_tendency=0.5,   # Context-dependent
        curiosity=0.6,              # Seeks opportunities
        risk_tolerance=0.7,         # High risk for high reward
        resource_sharing=0.2,       # Shares only when beneficial
        aggression=0.6,             # Uses force when advantageous
        sociability=0.5,            # Neutral social engagement
    ),
    "color": "purple",
    "symbol": "Op",
}
```

**Behavioral pattern:**

- Balanced traits create **context-dependent** behavior
- High risk tolerance → takes advantage of opportunities
- Moderate aggression → attacks when cost/benefit favors it
- Low sharing → keeps resources unless trade benefits

**Research questions:**

- Do opportunists outperform specialists?
- How do they interact with naive cooperators?
- Can populations evolve toward opportunism?

---

## Archetype Design Principles

### 1. Behavioral Coherence

Traits should create a **coherent behavioral pattern**, not random noise.

**Good:**

```python
# Peaceful hermit
cooperation_tendency=0.2, aggression=0.05, sociability=0.1
```

**Bad:**

```python
# Incoherent: highly social but extremely aggressive and uncooperative
cooperation_tendency=0.1, aggression=0.9, sociability=0.9
```

### 2. Differentiation from Built-Ins

Your custom archetype should occupy a **distinct region of trait space**.

Check existing archetypes:

```python
from cogniarch.agents.archetypes import ARCHETYPES

for name, config in ARCHETYPES.items():
    print(f"{name}: {config['traits']}")
```

Avoid creating near-duplicates of existing archetypes.

### 3. Testable Hypotheses

Design archetypes to answer **specific research questions**.

**Good:** "Does a scientist archetype (high curiosity, high sharing) spread knowledge faster than explorers?"

**Bad:** "Let's make a random archetype and see what happens."

---

## Advanced: Dynamic Archetypes

Create archetypes that **evolve their traits** based on outcomes:

```python
from cogniarch.agents.identity import PersonalityTraits

# Start as cautious scientist
initial_traits = PersonalityTraits(
    cooperation_tendency=0.7,
    curiosity=0.85,
    risk_tolerance=0.4,  # Initially cautious
    resource_sharing=0.6,
    aggression=0.15,
    sociability=0.6,
)

# Run simulation with trait evolution enabled
config = SimulationConfig(
    enable_evolution=True,  # Traits drift based on outcomes
    evolution_rate=0.01,    # Small drift per successful action
)
```

**Outcome:** Successful exploration increases `risk_tolerance` over time. Failed attacks reduce `aggression`.

[Learn more about trait evolution →](../research/findings.md#trait-evolution)

---

## Testing Your Archetype

### 1. Homogeneous Population Test

Spawn a population of **only your archetype** to study archetype-specific dynamics:

```python
config = SimulationConfig(
    num_agents=10,
    archetype_mix=ArchetypeMix(scientist=1.0),  # All scientists
)
```

**What to measure:**

- Survival rate
- Cooperation ratio
- Coalition formation
- Resource usage patterns

### 2. Heterogeneous Population Test

Mix your archetype with others to study **interactions**:

```python
config = SimulationConfig(
    num_agents=12,
    archetype_mix=ArchetypeMix(
        scientist=0.4,
        diplomat=0.3,
        aggressor=0.3,
    ),
)
```

**What to measure:**

- Who cooperates with whom?
- Who forms coalitions?
- Who attacks whom?
- Who survives longest?

### 3. Comparative Benchmark

Compare your archetype to built-ins:

```yaml title="scientist_benchmark.yaml"
name: "Scientist Benchmark"

base:
  world_width: 28
  max_ticks: 500
  num_agents: 10

conditions:
  - name: "scientist"
    overrides:
      archetype_mix: {scientist: 1.0}

  - name: "explorer"
    overrides:
      archetype_mix: {explorer: 1.0}

  - name: "diplomat"
    overrides:
      archetype_mix: {diplomat: 1.0}

replicates: 10
seed_start: 500
metrics: [survival_rate, cooperation_ratio, emergence_event_count]
```

Run it:

```bash
cogniarch experiment scientist_benchmark.yaml
```

---

## Common Pitfalls

### Pitfall 1: Extreme Trait Values

**Problem:** Setting all traits to 0.0 or 1.0 creates **degenerate behavior**.

```python
# BAD: Agent does nothing
PersonalityTraits(
    cooperation_tendency=0.0,
    curiosity=0.0,
    risk_tolerance=0.0,
    resource_sharing=0.0,
    aggression=0.0,
    sociability=0.0,
)
```

**Solution:** Use moderate values (0.3-0.7) for most traits, with 1-2 extreme values to define the archetype's **signature**.

### Pitfall 2: Ignoring Trait Interactions

**Problem:** Traits interact in non-obvious ways.

```python
# What does this mean?
PersonalityTraits(
    cooperation_tendency=0.9,   # Highly cooperative
    aggression=0.9,             # Highly aggressive
)
```

**Solution:** Simulate it and observe behavior. Use the live dashboard to watch SRIE pipeline decisions.

### Pitfall 3: No Clear Research Question

**Problem:** Creating archetypes without a hypothesis.

**Solution:** Start with a question:

- "Do highly curious agents discover more resources?"
- "Can guardians protect low-aggression populations?"
- "Do traders form denser trust networks?"

Then design an archetype to test it.

---

## Archetype Registry

All archetypes are stored in the global `ARCHETYPES` registry:

```python
from cogniarch.agents.archetypes import ARCHETYPES

# View all archetypes
for name in ARCHETYPES.keys():
    print(name)

# Access a specific archetype
scientist = ARCHETYPES["scientist"]
print(scientist["traits"])
print(scientist["description"])
```

### Persistent Custom Archetypes

To make your archetype available across runs, save it to a module:

```python title="my_archetypes.py"
from cogniarch.agents.archetypes import ARCHETYPES
from cogniarch.agents.identity import PersonalityTraits

def register_custom_archetypes():
    ARCHETYPES["scientist"] = {
        "description": "Methodical explorer",
        "traits": PersonalityTraits(
            cooperation_tendency=0.7,
            curiosity=0.85,
            risk_tolerance=0.6,
            resource_sharing=0.6,
            aggression=0.15,
            sociability=0.6,
        ),
        "color": "blue",
        "symbol": "Sc",
    }

    ARCHETYPES["trader"] = {
        # ... trader definition
    }
```

Then import it before running simulations:

```python
from my_archetypes import register_custom_archetypes
from cogniarch.simulation.engine import SimulationEngine

register_custom_archetypes()
engine = SimulationEngine(config)
```

---

## Summary

**Key steps:**

1. **Define traits** — Six values from 0.0 to 1.0
2. **Register archetype** — Add to `ARCHETYPES` registry
3. **Test in isolation** — Homogeneous population
4. **Test in mixed populations** — Heterogeneous interactions
5. **Benchmark against built-ins** — Statistical comparison

**Design principles:**

- **Behavioral coherence** — Traits should form a consistent personality
- **Differentiation** — Occupy unique trait space
- **Research-driven** — Answer specific questions

**Avoid:**

- Extreme trait values (all 0.0 or 1.0)
- Incoherent trait combinations
- Archetypes without research hypotheses

---

## Next Steps

- [Build Custom Decision Strategies →](custom-strategies.md)
- [Run Archetype Comparison Experiments →](../research/experiments.md)
- [View Benchmark Results →](../research/benchmarks.md)
