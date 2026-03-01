# CogniArch Examples

This directory contains example scripts and experiment configurations demonstrating various cogniarch features.

## Quick Start Examples

### 1. **quickstart.py** — Your First Simulation
```bash
python examples/quickstart.py
```
**What it does:**
- Spawns 5 agents with different archetypes (gatherer, explorer, diplomat, aggressor, survivalist)
- Runs 200-tick survival simulation in a 20×20 world
- Shows SRIE cognitive pipeline in action
- Prints survival report

**Good for:** Understanding the basics, first-time users

---

### 2. **plug_your_llm.py** — LLM Integration in 5 Minutes ⚡
```bash
# Local model (Ollama)
python examples/plug_your_llm.py ollama

# OpenAI
python examples/plug_your_llm.py openai --model gpt-4o-mini --api-key sk-...

# Anthropic Claude
python examples/plug_your_llm.py anthropic --model claude-sonnet-4-20250514 --api-key sk-ant-...

# Any custom endpoint
python examples/plug_your_llm.py custom --url http://localhost:8080/v1 --model mymodel
```

**What it does:**
1. ✅ Tests connection to your LLM endpoint
2. 🤖 Spawns 1 LLM-powered agent + 4 personality baselines
3. 🏃 Runs 100-tick survival simulation
4. 📊 Compares LLM vs personality-driven performance

**Supported providers:**
- Ollama (local)
- OpenAI API
- Anthropic Claude
- vLLM (local)
- LM Studio (local)
- Any OpenAI-compatible endpoint

**Good for:** Testing LLM decision-making, comparing models, quick benchmarks

**See also:** [LLM Integration Guide](../docs/llm-integration.md)

---

### 3. **custom_archetype.py** — Define Custom Personalities
```bash
python examples/custom_archetype.py
```
**What it does:**
- Defines a "scientist" archetype with high curiosity (0.85)
- Spawns scientist alongside built-in archetypes
- Compares trait evolution and behavior patterns
- Prints trait evolution table

**Good for:** Experimenting with personality configurations, trait-behavior research

---

## Experiment Configurations (YAML)

### 4. **llm_benchmark.yaml** — Full LLM Benchmark Suite
```bash
# Set environment variables
export AUTOCOG_LLM_BASE_URL="http://localhost:11434"
export AUTOCOG_LLM_MODEL="llama3.2"

# Run benchmark
python -m cogniarch.experiments.runner examples/llm_benchmark.yaml
```

**What it does:**
- Tests 3 conditions: LLM agent, personality baseline, dual-process baseline
- 5 replicates × 200 ticks per condition
- Measures: survival rate, cooperation, trust networks, emergence events
- Statistical analysis: t-tests, effect sizes
- Generates plots and summary reports

**Output:** `data/experiments/llm_benchmark/`

**Good for:** Rigorous LLM evaluation, publishable results, model comparison

---

### 5. **run_experiment.py** — Custom Experiment Runner
```bash
python examples/run_experiment.py
```
**What it does:**
- Demonstrates programmatic experiment configuration
- Shows how to define conditions, metrics, and analysis
- Runs experiment and saves results

**Good for:** Learning experiment API, custom experiments, automation

---

## API Client Examples

### 6. **llm_api_client.py** — Using the FastAPI Endpoints
```bash
# First, start the API server
uvicorn cogniarch.api.app:app --reload

# Then run the client
python examples/llm_api_client.py
```

**What it does:**
- Tests `/llm/test-connection` endpoint
- Runs `/llm/run-single-agent` simulation
- Optionally runs `/llm/benchmark` suite
- Demonstrates HTTP client usage with httpx

**Good for:** Integrating cogniarch into web apps, remote execution, REST API usage

---

## Usage Patterns

### Pattern 1: Quick Testing (No Installation)
```bash
# Clone repo
git clone https://github.com/upcomingsimplecoder/cogni.git
cd cogni

# Run examples directly (uses local imports)
python examples/quickstart.py
python examples/plug_your_llm.py ollama
```

### Pattern 2: Installed Package
```bash
# Install package
pip install -e .

# Run from anywhere
python -c "from cogniarch.simulation.engine import SimulationEngine; ..."
```

### Pattern 3: Development Mode
```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/test_llm_integration.py -v

# Run with live API
pip install -e ".[live]"
uvicorn cogniarch.api.app:app --reload
```

---

## Next Steps

1. **Start simple:** Run `quickstart.py` to understand the basics
2. **Add LLM:** Try `plug_your_llm.py` with your preferred provider
3. **Experiment:** Use `llm_benchmark.yaml` for rigorous evaluation
4. **Customize:** Create your own archetypes and experiment configs
5. **Integrate:** Use the API endpoints for web/app integration

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'cogniarch'"

**Fix 1:** Run from repo root:
```bash
cd C:/Users/jnagarajan/cogni
python examples/quickstart.py
```

**Fix 2:** Install package:
```bash
pip install -e .
```

### LLM Connection Issues

See [LLM Integration Guide](../docs/llm-integration.md#troubleshooting) for:
- Connection errors
- Model not found
- API key issues
- Performance optimization

### Slow Performance

**For LLM simulations:**
1. Use faster model (llama3.2 vs llama3.1:70b)
2. Increase call interval: `--llm-call-interval 10`
3. Use minimal prompts: `llm_prompt_version="v1_minimal"`

**For general simulations:**
1. Reduce world size: `world_width=16, world_height=16`
2. Fewer agents: `num_agents=3`
3. Shorter runs: `max_ticks=100`

---

## Contributing

Found a bug? Have an example to share?

1. Open an issue: https://github.com/upcomingsimplecoder/cogni/issues
2. Submit a PR: https://github.com/upcomingsimplecoder/cogni/pulls
3. Share experiments: Add your YAML configs to this directory!

---

## Documentation

- [Full Documentation](../docs/index.md)
- [LLM Integration Guide](../docs/llm-integration.md)
- [API Reference](../docs/code-reference.md)
- [Metrics Reference](../docs/metrics-reference.md)
