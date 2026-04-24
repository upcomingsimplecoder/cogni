# Agent Archetypes

Archetypes are **personality profiles** that define an agent's **behavioral disposition** through six core traits. cogniarch ships with 5 built-in archetypes, and you can create custom ones.

Archetypes enable **behavioral diversity** within populations — agents with the same cognitive architecture can behave very differently based on their personality traits.

---

## The Six Trait Dimensions

Every archetype is defined by **6 continuous traits**, each ranging from 0.0 to 1.0:

| Trait | What it controls | Low (0.0) | High (1.0) |
|-------|------------------|-----------|-----------|
| **cooperation_tendency** | Likelihood to cooperate vs defect in social dilemmas | Always defect | Always cooperate |
| **curiosity** | Drive to explore unknown areas | Stay near home | Roam widely |
| **risk_tolerance** | Willingness to take dangerous actions | Extremely cautious | Reckless |
| **resource_sharing** | Generosity with food/water | Hoard resources | Share freely |
| **aggression** | Likelihood to attack other agents | Never attack | Attack frequently |
| **sociability** | Drive to interact with others | Solitary | Highly social |

Traits are used by the **PersonalityStrategy** to modulate goal urgency and action selection.

---

## Built-In Archetypes

### Gatherer

**Philosophy:** Stockpile resources, avoid risk, stay safe.

| Trait | Value | Behavior |
|-------|-------|----------|
| cooperation_tendency | 0.3 | Mild cooperation |
| curiosity | 0.2 | Low exploration |
| risk_tolerance | 0.3 | Risk-averse |
| resource_sharing | 0.2 | Hoards resources |
| aggression | 0.1 | Rarely attacks |
| sociability | 0.3 | Somewhat solitary |

**Behavioral pattern:**

- Gathers food and water obsessively
- Avoids other agents
- Rarely explores beyond vision radius
- Survives long but contributes little to cooperation

**When to use:**

- Baseline survival studies
- Risk-aversion experiments
- Testing hoarding behaviors

**Color:** Green | **Symbol:** Ga

---

### Explorer

**Philosophy:** Roam widely, discover new areas, share findings.

| Trait | Value | Behavior |
|-------|-------|----------|
| cooperation_tendency | 0.5 | Neutral cooperation |
| curiosity | 0.9 | **High exploration** |
| risk_tolerance | 0.7 | **Risk-tolerant** |
| resource_sharing | 0.4 | Moderate sharing |
| aggression | 0.2 | Low aggression |
| sociability | 0.5 | Moderately social |

**Behavioral pattern:**

- Explores aggressively
- Discovers resources first
- Sometimes shares findings with others
- Dies often from overexploration (hunger/thirst in remote areas)

**When to use:**

- Exploration dynamics studies
- Discovery and innovation experiments
- Testing information sharing

**Color:** Yellow | **Symbol:** Ex

---

### Diplomat

**Philosophy:** Build alliances, negotiate, cooperate widely.

| Trait | Value | Behavior |
|-------|-------|----------|
| cooperation_tendency | 0.9 | **Always cooperates** |
| curiosity | 0.4 | Moderate exploration |
| risk_tolerance | 0.4 | Moderate risk |
| resource_sharing | 0.8 | **Very generous** |
| aggression | 0.05 | **Almost never attacks** |
| sociability | 0.9 | **Highly social** |

**Behavioral pattern:**

- Forms coalitions early
- Shares resources generously
- Never initiates attacks
- Vulnerable to exploitation by aggressors

**When to use:**

- Cooperation dynamics studies
- Coalition formation experiments
- Trust network analysis

**Color:** Blue | **Symbol:** Di

---

### Aggressor

**Philosophy:** Take what you need by force. Dominate territory.

| Trait | Value | Behavior |
|-------|-------|----------|
| cooperation_tendency | 0.1 | Rarely cooperates |
| curiosity | 0.3 | Low exploration |
| risk_tolerance | 0.8 | **High risk** |
| resource_sharing | 0.05 | **Almost never shares** |
| aggression | 0.9 | **Attacks frequently** |
| sociability | 0.4 | Moderately social (for dominance) |

**Behavioral pattern:**

- Attacks weaker agents
- Steals resources
- Territorial (guards resource patches)
- Dies from retaliation or resource depletion

**When to use:**

- Aggression dynamics studies
- Testing coalition defense mechanisms
- Conflict escalation experiments

**Color:** Red | **Symbol:** Ag

---

### Survivalist

**Philosophy:** Balanced, cautious, self-sufficient.

| Trait | Value | Behavior |
|-------|-------|----------|
| cooperation_tendency | 0.5 | Neutral |
| curiosity | 0.5 | Neutral |
| risk_tolerance | 0.5 | Neutral |
| resource_sharing | 0.3 | Low sharing |
| aggression | 0.3 | Low aggression |
| sociability | 0.4 | Low social |

**Behavioral pattern:**

- Balanced survival strategy
- Adapts to local conditions
- Doesn't specialize in any behavior
- Survives well in diverse environments

**When to use:**

- Control condition (neutral archetype)
- Testing adaptability
- Baseline comparisons

**Color:** Gray | **Symbol:** Su

---

## Archetype Comparison Table

| Archetype | Cooperation | Curiosity | Risk | Sharing | Aggression | Sociability | Survival Strategy |
|-----------|:-----------:|:---------:|:----:|:-------:|:----------:|:-----------:|-------------------|
| **Gatherer** | 0.3 | 0.2 | 0.3 | 0.2 | 0.1 | 0.3 | Stockpile & hide |
| **Explorer** | 0.5 | 0.9 | 0.7 | 0.4 | 0.2 | 0.5 | Explore & discover |
| **Diplomat** | 0.9 | 0.4 | 0.4 | 0.8 | 0.05 | 0.9 | Cooperate & share |
| **Aggressor** | 0.1 | 0.3 | 0.8 | 0.05 | 0.9 | 0.4 | Dominate & take |
| **Survivalist** | 0.5 | 0.5 | 0.5 | 0.3 | 0.3 | 0.4 | Balanced & cautious |

---

## How Traits Affect Behavior

Traits modulate **goal urgency** in the PersonalityStrategy:

```python
# Example: Deciding whether to explore
explore_urgency = curiosity * (1.0 - urgency_modifier) * explore_affordance

# Example: Deciding whether to attack
attack_urgency = aggression * combat_affordance * (1.0 + risk_tolerance)

# Example: Deciding whether to share
share_urgency = resource_sharing * opportunity_score * sociability
```

**Key insight:** Traits don't directly cause actions. They **bias urgency scores**, which compete with needs and environmental affordances.

---

## Trait Evolution

When you enable `--evolution`, traits **drift over time** based on action outcomes:

```python
# If sharing succeeded (got resources back), reinforce sharing
if action == "share" and outcome == "success":
    agent.traits.resource_sharing += 0.01  # Small positive drift

# If aggression failed (got attacked back), reduce aggression
if action == "attack" and outcome == "failure":
    agent.traits.aggression -= 0.02  # Larger negative drift
```

This creates **feedback loops** where successful behaviors reinforce their associated traits.

[Learn more about trait evolution →](../research/findings.md#trait-evolution)

---

## Custom Archetype Example

Create a custom archetype by adding to the `ARCHETYPES` registry:

```python
from cogniarch.agents.archetypes import ARCHETYPES
from cogniarch.agents.identity import PersonalityTraits

ARCHETYPES["scientist"] = {
    "description": "Explores methodically, shares discoveries",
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
```

Then use it:

```python
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.agents.archetypes import create_agent_profile

profile = create_agent_profile(archetype="scientist")
engine.spawn_agent(profile)
```

[Full guide: Creating Custom Archetypes →](../extending/custom-archetypes.md)

---

## Archetype Distribution

### Default Mix (Uniform)

By default, cogniarch spawns agents with **uniform archetype distribution**:

```bash
cogniarch --agents=10  # 2 of each archetype
```

### Custom Mix

Specify custom distributions:

```python
from cogniarch.config import SimulationConfig, ArchetypeMix

config = SimulationConfig(
    num_agents=10,
    archetype_mix=ArchetypeMix(
        gatherer=0.3,   # 30%
        diplomat=0.5,   # 50%
        aggressor=0.2,  # 20%
        # Others: 0%
    )
)
```

### Homogeneous Populations

Test archetype-specific dynamics:

```python
config = SimulationConfig(
    num_agents=10,
    archetype_mix=ArchetypeMix(diplomat=1.0)  # All diplomats
)
```

!!! tip "Experimental Design"
    Homogeneous populations reveal **archetype-specific dynamics**. Heterogeneous populations reveal **archetype interactions**.

---

## Archetype Performance (Benchmark Results)

From the 56,000+ simulation study:

### Survival Rate by Archetype

| Archetype | Avg Survival Ticks | Survival Rate |
|-----------|-------------------:|:-------------:|
| Gatherer | 210 ± 12 | 68% |
| Diplomat | 195 ± 18 | 62% |
| Survivalist | 198 ± 15 | 65% |
| Explorer | 142 ± 22 | 41% |
| Aggressor | 156 ± 28 | 48% |

**Key finding:** Risk-averse archetypes (gatherer, survivalist) survive longer. High-risk archetypes (explorer, aggressor) die early but drive emergence.

### Cooperation Events by Archetype

| Archetype | Avg Cooperation Events |
|-----------|----------------------:|
| Diplomat | 42.3 |
| Explorer | 18.6 |
| Survivalist | 12.4 |
| Gatherer | 8.1 |
| Aggressor | 2.3 |

**Key finding:** High cooperation/sociability traits drive cooperation events.

### Aggression Events by Archetype

| Archetype | Avg Aggression Events |
|-----------|----------------------:|
| Aggressor | 24.2 |
| Survivalist | 4.1 |
| Explorer | 3.8 |
| Gatherer | 1.2 |
| Diplomat | 0.3 |

**Key finding:** Aggression trait has near-perfect correlation with aggression events.

[View full benchmark results →](../research/benchmarks.md)

---

## Design Guidelines

### For Cooperative Studies

- Use **diplomat**, **explorer**, **survivalist**
- Avoid **aggressor** unless testing exploitation
- Enable `--tom` and `--coalitions`

### For Conflict Studies

- Mix **aggressor** with **diplomat** and **gatherer**
- Enables exploitation dynamics
- Test coalition defense mechanisms

### For Exploration Studies

- Use **explorer** and **survivalist**
- Large worlds (40×40+)
- Sparse resources

### For Trait Evolution Studies

- Homogeneous populations (all same archetype)
- Long simulations (1000+ ticks)
- Enable `--evolution`
- Measure trait drift over time

---

## Summary

**Key takeaways:**

1. **Archetypes = trait profiles** — 6 dimensions define behavioral disposition
2. **Traits modulate urgency** — They don't hardcode actions, they bias goal selection
3. **Diversity matters** — Heterogeneous populations enable richer dynamics
4. **Traits evolve** — Successful behaviors reinforce their associated traits
5. **Aggression dominates** — The only trait that reliably predicts survival outcomes

**Design principle:**

> Use **diplomat** for cooperation, **aggressor** for conflict, **explorer** for discovery, **gatherer** for survival, **survivalist** for control.

---

## Next Steps

- [Create Custom Archetypes →](../extending/custom-archetypes.md)
- [Understand Decision Strategies →](strategies.md)
- [Read Key Findings →](../research/findings.md)
