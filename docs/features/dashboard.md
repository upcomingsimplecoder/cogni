# Live Dashboard

The cogniarch **live dashboard** is a WebSocket-powered real-time visualization system that provides **5 switchable lenses** into your simulation. Each lens reveals a different aspect of agent cognition, social dynamics, and emergent behavior.

---

## Launching the Dashboard

### Installation

The live dashboard requires the `live` optional dependencies:

```bash
pip install cogniarch[live]
```

### Start a Live Simulation

```bash
cogniarch --live --live-port=8001 --agents=8
```

Then open your browser to:

```
http://localhost:8001
```

### Full-Featured Demo

For the most impressive demo, enable all subsystems:

```bash
cogniarch --live --live-port=8001 --agents=8 \
  --tom --coalitions --language --evolution --metacognition \
  --architecture=dual_process --ticks=2000
```

---

## The Five Lenses

The dashboard provides **5 visualization lenses**, each showing a different layer of the simulation:

### 1. Physical Lens

**What it shows:** Agent positions, resources, terrain, movement

**Key elements:**

- **Agent markers** — Color-coded by archetype
- **Resource tiles** — Food (green), water (blue), energy (yellow)
- **Movement trails** — Agent paths over last N ticks
- **Terrain** — Walls, obstacles, safe zones

**Key bindings:**

- `1` — Switch to Physical lens
- `T` — Toggle movement trails
- `A` — Toggle all trails vs selected agent only

**Use case:** Spatial dynamics, resource competition, territorial behavior

---

### 2. Social Lens

**What it shows:** Trust networks, coalitions, relationships

**Key elements:**

- **Trust lines** — Width = trust level, color = relationship type (green = positive, red = negative)
- **Coalition hulls** — Convex hulls around coalition members
- **Relationship inspector** — Click an agent to see all relationships

**Key bindings:**

- `2` — Switch to Social lens
- `R` — Toggle all trust lines
- `C` — Toggle coalition hulls

**Use case:** Coalition formation, trust dynamics, social networks

**Example insights:**

- Watch coalitions form between high-cooperation agents
- See trust lines break when agents attack each other
- Observe diplomat agents building dense trust networks

---

### 3. Cognitive Lens

**What it shows:** SRIE pipeline, deliberation, Theory of Mind, metacognition

**Key elements:**

- **SRIE cascade** — Visualize sensation → reflection → intention flow
- **Deliberation heatmap** — Show which agents are using System 2 thinking
- **ToM prediction arrows** — Show who is modeling whom
- **Calibration curves** — Metacognitive accuracy over time

**Key bindings:**

- `3` — Switch to Cognitive lens
- `D` — Toggle deliberation heatmap
- `M` — Toggle Theory of Mind prediction arrows

**Use case:** Cognitive architecture comparisons, deliberation triggers, metacognitive calibration

**Example insights:**

- See dual-process agents deliberate under high threat
- Watch ToM-enabled agents predict each other's actions
- Observe metacognitive agents adjust confidence based on FOK

---

### 4. Cultural Lens

**What it shows:** Language, cultural transmission, behavioral variants

**Key elements:**

- **Cultural group territories** — Color-coded by dominant cultural variant
- **Language bubbles** — Show agent communication with symbol meanings
- **Transmission events** — Arrows showing behavior copying
- **Variant frequencies** — Time series of cultural variant adoption

**Key bindings:**

- `4` — Switch to Cultural lens
- `L` — Toggle language bubbles
- `T` — Toggle transmission event lines

**Use case:** Cultural evolution, emergent language, social learning

**Example insights:**

- Watch language symbols spread through populations
- See cultural variants compete and replace each other
- Observe transmission biases (prestige, success rate)

---

### 5. Temporal Lens

**What it shows:** Agent histories, metric timeseries, emergence events

**Key elements:**

- **Agent movement trails** — Full trajectory history
- **Metric sparklines** — Survival rate, cooperation ratio, aggression over time
- **Action history** — Per-agent action log (last 20 actions)
- **Emergence events** — Coalition formations, language inventions, first attacks

**Key bindings:**

- `5` — Switch to Temporal lens
- `T` — Toggle trails
- `A` — Toggle all/selected trails

**Use case:** Temporal dynamics, event detection, outcome prediction

**Example insights:**

- See when cooperation breaks down
- Watch aggression spikes during resource scarcity
- Observe coalition formation timing

---

## Dashboard Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  [Physical] [Social] [Cognitive] [Cultural] [Temporal]          │  ← Lens selector
├─────────────────────────────────────┬───────────────────────────┤
│                                     │  Agent Inspector          │
│                                     │  ─────────────────────    │
│          Simulation Canvas          │  Agent_3 (Diplomat)       │
│                                     │                           │
│                                     │  Health: 82%              │
│          (28×28 grid)               │  Hunger: 0.42             │
│                                     │  Thirst: 0.35             │
│                                     │  Energy: 0.68             │
│                                     │                           │
│                                     │  Goal: satisfy_hunger     │
│                                     │  Confidence: 0.78         │
│                                     │                           │
│                                     │  Relationships: 4         │
│                                     │  Coalition: Coalition_1   │
│                                     │                           │
├─────────────────────────────────────┴───────────────────────────┤
│  Tick: 342 | Alive: 6/8 | Coalitions: 2 | Messages: 15         │  ← Status bar
└─────────────────────────────────────────────────────────────────┘
```

---

## Agent Inspector Panel

Click any agent to open the **inspector panel** with detailed state:

### Basic Info

- **Archetype** — Gatherer, Explorer, Diplomat, Aggressor, Survivalist
- **Alive** — True/False
- **Health** — 0-100%
- **Position** — (x, y) coordinates

### Needs

- **Hunger** — 0.0-1.0 (1.0 = starving)
- **Thirst** — 0.0-1.0
- **Energy** — 0.0-1.0

### Cognition

- **Current Goal** — satisfy_hunger, explore, flee, etc.
- **Confidence** — 0.0-1.0
- **Deliberation Active** — True/False (if deliberating this tick)

### Social

- **Relationships** — List of other agents with trust levels
- **Coalition** — Current coalition membership (if any)
- **ToM Models** — Mental models of other agents (if ToM enabled)

### Language (if enabled)

- **Vocabulary Size** — Number of symbols known
- **Top Symbols** — Most-used symbols with meanings

### Metacognition (if enabled)

- **Feeling-of-Knowing** — Current FOK value
- **Calibration Accuracy** — Prediction accuracy over time

---

## Metrics Panel

Real-time metrics displayed in the bottom status bar:

| Metric | Description |
|--------|-------------|
| **Tick** | Current simulation tick |
| **Alive** | Living agents / total agents |
| **Coalitions** | Number of active coalitions |
| **Messages** | Messages sent this tick |
| **Cooperation Events** | Sharing/helping actions this tick |
| **Aggression Events** | Attacks this tick |
| **Deliberations** | Agents using System 2 thinking this tick |

---

## Keyboard Shortcuts

### Global

| Key | Action |
|-----|--------|
| `Space` | Pause/Resume simulation |
| `S` | Step forward one tick (when paused) |
| `R` | Reset simulation |
| `ESC` | Close inspector panel |

### Lens Selection

| Key | Action |
|-----|--------|
| `1` | Physical lens |
| `2` | Social lens |
| `3` | Cognitive lens |
| `4` | Cultural lens |
| `5` | Temporal lens |

### Lens-Specific

| Key | Physical | Social | Cognitive | Cultural | Temporal |
|-----|----------|--------|-----------|----------|----------|
| `T` | Toggle trails | — | Toggle ToM arrows | Toggle transmission | Toggle trails |
| `R` | — | Toggle trust lines | — | — | — |
| `C` | — | Toggle coalition hulls | — | — | — |
| `D` | — | — | Toggle deliberation heatmap | — | — |
| `M` | — | — | Toggle ToM lines | — | — |
| `L` | — | — | — | Toggle language bubbles | — |
| `A` | Toggle all/selected | — | — | — | Toggle all/selected |

---

## Data Flow

The dashboard uses **WebSocket** for real-time updates:

```
SimulationEngine → tick_to_json() → WebSocket Server → Browser Client → Canvas
```

**Update frequency:** 10-30 FPS (configurable)

**Data size per tick:** ~32KB for 20 agents with all subsystems enabled

[See full data flow diagram →](../data-flow.md)

---

## Performance Tips

### For Large Populations (15+ agents)

- Disable expensive subsystems: Don't use `--tom`, `--language`, `--metacognition` together
- Reduce update frequency: Configure WebSocket to send updates every 3rd tick
- Use Physical lens only: Social/Cognitive lenses are more expensive

### For Long Simulations (2000+ ticks)

- Disable trails: Trails consume memory over time
- Limit inspector updates: Only update inspector when agent is clicked
- Use headless mode for bulk of simulation, then switch to live for final 500 ticks

---

## Comparison to Static Dashboard

cogniarch also supports a **static dashboard** generated after simulation completes:

```bash
cogniarch --record --dashboard --output-dir=./data/sim_001
```

This creates a standalone HTML file with:

- Final agent positions
- Summary metrics
- Relationship graphs
- Metric time series

**When to use:**

- **Live dashboard** — Real-time observation, debugging, demos
- **Static dashboard** — Batch experiments, reproducibility, sharing results

---

## Example Use Cases

### 1. Debugging Cognitive Pipelines

**Lens:** Cognitive

**What to watch:**

- SRIE cascade for specific agents
- When deliberation triggers
- How reflection affordances change over time

**Example:** "Why does Agent_3 keep attacking when hunger is high?"

1. Switch to Cognitive lens
2. Click Agent_3
3. Watch SRIE cascade
4. Notice `combat_affordance = 0.85` (architecture bias)
5. Conclusion: Architecture makes Agent_3 perceive combat as more viable than gathering

---

### 2. Studying Coalition Formation

**Lens:** Social

**What to watch:**

- Trust lines forming/breaking
- Coalition hulls emerging
- Relationship inspector for coalition members

**Example:** "Do coalitions form faster with dual-process architecture?"

1. Run two simulations side-by-side (reactive vs dual-process)
2. Switch to Social lens
3. Count coalitions at tick 200
4. Measure coalition size and trust density

---

### 3. Tracking Language Evolution

**Lens:** Cultural

**What to watch:**

- Language bubbles showing symbol meanings
- Transmission events (who learns from whom)
- Variant frequency over time

**Example:** "How do symbols spread through populations?"

1. Enable `--language` and `--evolution`
2. Switch to Cultural lens
3. Toggle language bubbles
4. Watch first symbol invention (tick ~50)
5. Observe spread via transmission events
6. Measure adoption rate and convergence time

---

### 4. Visualizing Emergence Events

**Lens:** Temporal

**What to watch:**

- Emergence event markers (coalition formations, first attacks, language inventions)
- Metric sparklines (cooperation ratio over time)
- Action history (what led to this event?)

**Example:** "When does cooperation break down?"

1. Enable `--tom` and `--coalitions`
2. Switch to Temporal lens
3. Watch cooperation ratio sparkline
4. Notice sharp drop at tick 287
5. Scrub back to tick 280, switch to Social lens
6. See trust line break between Agent_2 and Agent_5 (aggression event)

---

## Technical Details

### WebSocket Protocol

```json
{
  "tick": 342,
  "agents": [
    {
      "id": "agent_0",
      "position": [12, 8],
      "health": 0.82,
      "needs": {"hunger": 0.42, "thirst": 0.35},
      "srie": {
        "sensation_summary": {...},
        "reflection": {...},
        "intention": {...}
      },
      "social_relationships": {...},
      "tom": {...},
      "language": {...}
    }
  ],
  "metrics": {
    "alive_count": 6,
    "coalition_count": 2,
    "cooperation_events": 3
  }
}
```

### Browser Rendering

- **Canvas API** for agent positions and trails
- **SVG** for relationship lines and hulls
- **React** for UI components and inspector panel
- **D3.js** for metric sparklines

---

## Summary

The live dashboard provides **5 lenses** into your simulation:

1. **Physical** — Positions, resources, movement
2. **Social** — Trust networks, coalitions, relationships
3. **Cognitive** — SRIE pipeline, deliberation, ToM, metacognition
4. **Cultural** — Language, transmission, cultural variants
5. **Temporal** — Histories, metrics, emergence events

**Design principle:**

> Start with **Physical** to understand spatial dynamics. Switch to **Social** for coalition studies. Use **Cognitive** for architecture debugging. Enable **Cultural** for language evolution. Check **Temporal** for event timing.

---

## Next Steps

- [Run Your First Simulation →](../getting-started/quickstart.md)
- [Enable Theory of Mind →](../concepts/strategies.md#theoryofmindstrategy)
- [Understand the Data Flow →](../data-flow.md)
