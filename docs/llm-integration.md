# LLM Integration Guide

Plug any OpenAI-compatible LLM into cogniarch in 5 minutes and benchmark its decision-making capabilities against personality-driven baselines.

## Quick Start

### 1. Choose Your LLM Provider

cogniarch supports any OpenAI-compatible endpoint:

| Provider | Base URL | Default Model | Setup |
|----------|----------|---------------|-------|
| **Ollama** | `http://localhost:11434` | `llama3.2` | [Download](https://ollama.com/download) → `ollama serve` |
| **OpenAI** | `https://api.openai.com` | `gpt-4o-mini` | Get [API key](https://platform.openai.com/api-keys) |
| **Anthropic** | `https://api.anthropic.com` | `claude-sonnet-4-20250514` | Get [API key](https://console.anthropic.com/settings/keys) |
| **vLLM** | `http://localhost:8000` | (custom) | `pip install vllm` → `vllm serve <model>` |
| **LM Studio** | `http://localhost:1234` | (custom) | [Download](https://lmstudio.ai/) |
| **Custom** | (any) | (any) | Point to any OpenAI-compatible endpoint |

### 2. Run the Quickstart

```bash
# Local model (Ollama)
python examples/plug_your_llm.py ollama

# OpenAI
python examples/plug_your_llm.py openai --model gpt-4o-mini --api-key sk-...

# Anthropic Claude
python examples/plug_your_llm.py anthropic \
  --model claude-sonnet-4-20250514 \
  --api-key sk-ant-...

# Custom endpoint
python examples/plug_your_llm.py custom \
  --url http://localhost:8080/v1 \
  --model mymodel
```

**What this does:**
1. ✅ Verifies connection to your LLM endpoint
2. 🤖 Spawns 5 agents: **1 LLM-powered** + 4 personality baselines
3. ⚡ Runs 100-tick survival simulation
4. 📊 Compares LLM agent performance to baselines

### 3. Interpret Results

The quickstart prints a comparison table:

```
┌─────────────┬──────────┬────────────┬──────────┬───────────┐
│ Agent       │ Type     │ Survived   │ Duration │ LLM Calls │
├─────────────┼──────────┼────────────┼──────────┼───────────┤
│ diplomat_0  │ LLM      │ ✓          │ 100t     │ 20        │
│ gatherer_1  │ Persona  │ ✓          │ 100t     │ —         │
│ explorer_2  │ Persona  │ ✗          │ 67t      │ —         │
│ ...         │ ...      │ ...        │ ...      │ ...       │
└─────────────┴──────────┴────────────┴──────────┴───────────┘

LLM Performance:
  Avg decision confidence: 0.74
  Avg inference latency: 120ms
  Survival: ✓ (100 ticks)

Decision breakdown:
  forage_food: 8
  socialize: 6
  explore: 4
  rest: 2
```

**Key metrics:**
- **Survival rate**: Did the LLM agent survive vs baselines?
- **Decision confidence**: How certain was the LLM about its choices?
- **Decision distribution**: What strategies did it employ?

---

## Advanced: Full Benchmark Suite

Run the LLM through comprehensive scenario testing:

```bash
# Set environment variables (or use CLI flags)
export AUTOCOG_LLM_BASE_URL="http://localhost:11434"
export AUTOCOG_LLM_MODEL="llama3.2"

# Run benchmark experiment
python -m cogniarch.experiments.runner examples/llm_benchmark.yaml
```

This runs **3 conditions** across **5 replicates**:
1. **LLM agent**: Your model + personality baselines
2. **Personality baseline**: All agents use personality strategies
3. **Dual-process baseline**: All agents use dual-process architecture

**Scenarios tested:**
- **Survival**: Resource management, threat avoidance
- **Cooperation**: Social interactions, resource sharing
- **Emergence**: Clustering, territorial behavior

**Output:** Statistical comparison (t-tests, effect sizes) + plots in `data/experiments/llm_benchmark/`

---

## Integration Patterns

### Pattern 1: Single LLM Agent (Quickstart)

```python
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.cognition.strategies.llm import LLMStrategy

# Spawn agents normally
config = SimulationConfig(num_agents=5)
engine = SimulationEngine(config)
engine.setup_multi_agent()

# Override one agent's strategy
first_agent = engine.agents[0]
llm_strategy = LLMStrategy(
    base_url="http://localhost:11434/v1",
    model="llama3.2",
    call_interval=5,  # LLM every 5 ticks (caching between)
    archetype=first_agent.profile.archetype,
)

awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
awareness_loop.strategy = llm_strategy

# Run simulation
while not engine.is_over():
    engine.step_all()
```

### Pattern 2: All LLM Agents (Homogeneous)

```python
config = SimulationConfig(
    num_agents=5,
    llm_strategy_enabled=True,
    llm_base_url="http://localhost:11434",
    llm_model="llama3.2",
    llm_call_interval=5,
)

engine = SimulationEngine(config)
engine.setup_multi_agent()  # All agents use LLMStrategy

while not engine.is_over():
    engine.step_all()
```

### Pattern 3: Multi-Model Comparison

```python
# Spawn agents
config = SimulationConfig(num_agents=3, llm_strategy_enabled=False)
engine = SimulationEngine(config)
engine.setup_multi_agent()

# Agent 0: GPT-4
agent_0_loop = engine.registry.get_awareness_loop(engine.agents[0].agent_id)
agent_0_loop.strategy = LLMStrategy(
    base_url="https://api.openai.com/v1",
    model="gpt-4o",
    api_key=os.getenv("OPENAI_API_KEY"),
)

# Agent 1: Claude
agent_1_loop = engine.registry.get_awareness_loop(engine.agents[1].agent_id)
agent_1_loop.strategy = LLMStrategy(
    base_url="https://api.anthropic.com/v1",
    model="claude-sonnet-4-20250514",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
)

# Agent 2: Local Llama
agent_2_loop = engine.registry.get_awareness_loop(engine.agents[2].agent_id)
agent_2_loop.strategy = LLMStrategy(
    base_url="http://localhost:11434/v1",
    model="llama3.2",
)

# Run and compare
while not engine.is_over():
    engine.step_all()
```

---

## API Endpoints (FastAPI)

Start the API server:

```bash
pip install "cogniarch[live]"
uvicorn cogniarch.api.app:app --reload
```

### Test Connection

```bash
curl -X POST http://localhost:8000/llm/test-connection \
  -H "Content-Type: application/json" \
  -d '{
    "base_url": "http://localhost:11434",
    "model": "llama3.2"
  }'
```

**Response:**
```json
{
  "success": true,
  "message": "Connection verified",
  "latency_ms": 120.5,
  "model_response": "online"
}
```

### Run Single-Agent Simulation

```bash
curl -X POST http://localhost:8000/llm/run-single-agent \
  -H "Content-Type: application/json" \
  -d '{
    "base_url": "http://localhost:11434",
    "model": "llama3.2",
    "ticks": 100,
    "num_agents": 5,
    "archetype": "diplomat"
  }'
```

**Response:**
```json
{
  "total_ticks": 100,
  "agents": [
    {
      "agent_id": "abc123",
      "name": "diplomat_0",
      "archetype": "diplomat",
      "type": "LLM",
      "survived": true,
      "ticks_alive": 100,
      "final_needs": {"hunger": 45, "thirst": 50, "energy": 60}
    },
    ...
  ],
  "llm_agent_id": "abc123",
  "llm_decisions": 20,
  "llm_avg_confidence": 0.74
}
```

### Run Benchmark Suite

```bash
curl -X POST http://localhost:8000/llm/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "base_url": "http://localhost:11434",
    "model": "llama3.2",
    "scenarios": ["survival", "cooperation", "trust"],
    "ticks_per_scenario": 200
  }'
```

**Response:**
```json
{
  "scenarios": [
    {
      "scenario": "survival",
      "survival_rate": 0.83,
      "avg_cooperation_actions": 0.25,
      "avg_trust_network_density": 0.18,
      "emergence_events": 2,
      "llm_decision_count": 40
    },
    ...
  ],
  "overall_score": 0.67,
  "baseline_comparison": {
    "vs_personality": 0.12,
    "vs_reactive": 0.22
  }
}
```

---

## How It Works

### LLMStrategy Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Awareness Loop                           │
│  (Sensation → Reflection → Intention → Expression)          │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
                  ┌─────────────────────┐
                  │   LLMStrategy       │
                  │                     │
                  │  - Call interval: 5 │◄─── Only calls LLM
                  │  - Fallback: Persona│     every N ticks
                  │  - Tier selection   │     (caches between)
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Model Tier         │
                  │  Selection          │
                  │                     │
                  │  • Fast: Routine    │
                  │  • Standard: Social │
                  │  • Deep: Critical   │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Context Builder    │
                  │                     │
                  │  • Own state        │
                  │  • Visible agents   │
                  │  • Resources        │
                  │  • Episodic memory  │
                  │  • Social memory    │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  LLM API Call       │
                  │  (OpenAI-compatible)│
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Response Parser    │
                  │  (JSON → Intention) │
                  └─────────────────────┘
```

### Prompt Structure

**System Prompt:**
```
You are a {archetype} agent in a survival simulation.

Personality traits:
- exploration: 0.7 (high curiosity)
- aggression: 0.2 (peaceful)
- cooperation: 0.8 (socially oriented)
...

Available goals: forage_food, forage_water, rest, explore,
socialize, attack, flee, share_resources

Respond in JSON:
{"goal": "...", "target_agent": "...", "confidence": 0.0-1.0, "reason": "..."}
```

**User Prompt (v2_rich):**
```
Tick: 42
Position: (15, 8)
Needs: hunger=35, thirst=40, energy=55, health=90

Visible agents:
  - gatherer_1 at (14, 9), distance=1.4, trust=0.6
  - aggressor_3 at (16, 7), distance=1.4, trust=0.1

Nearby resources:
  - berries (3) at (15, 10)
  - water (2) at (13, 8)

Episodic memory (last 5 events):
  - Tick 40: Socialized with gatherer_1 (positive)
  - Tick 38: Fled from aggressor_3 (threat)
  - Tick 35: Foraged berries successfully
  ...

What do you do?
```

**LLM Response:**
```json
{
  "goal": "forage_food",
  "target_agent": null,
  "confidence": 0.85,
  "reason": "Hunger at 35 (moderate), berries nearby, aggressor is distant"
}
```

### Caching & Performance

- **Call interval**: LLM called every N ticks (default: 5)
  - Between calls: Uses `PersonalityStrategy` fallback
  - Reduces API cost by 80% while maintaining strategic coherence

- **Model tiers**:
  - **Fast model** (e.g., `llama3.2`, `gpt-3.5-turbo`): Routine decisions
  - **Deep model** (e.g., `gpt-4o`, `claude-sonnet-4`): Critical situations

- **Prompt caching**: System prompt cached for 5 minutes

---

## Troubleshooting

### Connection Errors

```
❌ Connection refused: [Errno 111] Connection refused
```

**Fix:**
- Ollama: Run `ollama serve` first
- vLLM: Check server is running with `curl http://localhost:8000/health`
- Custom: Verify endpoint URL is correct

### Model Not Found

```
❌ Error: The model `llama3.2` does not exist
```

**Fix (Ollama):**
```bash
ollama pull llama3.2
ollama list  # Verify model downloaded
```

### API Key Issues

```
❌ Error: Incorrect API key provided
```

**Fix:**
- OpenAI: Get key from https://platform.openai.com/api-keys
- Anthropic: Get key from https://console.anthropic.com/settings/keys
- Set via `--api-key` flag or `AUTOCOG_LLM_API_KEY` env var

### Slow Performance

**Symptoms:** LLM calls take >5 seconds

**Fix:**
1. Use faster model: `--model llama3.2` instead of `--model llama3.1:70b`
2. Reduce context: Set `llm_prompt_version=v1_minimal`
3. Increase call interval: `--llm-call-interval 10`
4. Use local model (Ollama/vLLM) instead of cloud API

---

## Next Steps

1. **Benchmark your model**: Run `examples/llm_benchmark.yaml`
2. **Try different archetypes**: Set `archetype="explorer"` or `"aggressor"`
3. **Multi-model comparison**: Pit GPT-4 vs Claude vs Llama in same simulation
4. **Integrate into experiments**: Add LLM condition to your YAML experiments
5. **Custom prompts**: Modify `cognition/prompts.py` for domain-specific tasks

**Questions?** Check the [API Reference](code-reference.md) or open an issue on [GitHub](https://github.com/upcomingsimplecoder/cogni/issues).
