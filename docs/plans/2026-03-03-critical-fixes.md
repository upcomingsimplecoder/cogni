# Critical Fixes Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fix 7 verified critical/high/medium issues found during codebase audit

**Architecture:** Targeted fixes to existing modules — no new modules needed. Each fix is self-contained. Config validation uses Pydantic Field validators. Memory fixes use `collections.deque`. API gets a `/simulate` endpoint + WebSocket. Dashboard gets enriched snapshot data. LLM strategy gets proper error logging.

**Tech Stack:** Python 3.12+, Pydantic 2.x, FastAPI, collections.deque, asyncio

---

## Audit Corrections

The initial audit reported 10 issues. Deep code investigation found **3 were false positives**:
- ~~Issue #2 (Persistence orphaned)~~ → **FALSE**: `main.py:386-426` fully wires CheckpointManager
- ~~Issue #3 (Planning can't execute)~~ → **FALSE**: `engine.py:828` calls `planner.report_action_result()`, `get_next_action()` advances plans
- ~~Issue #5 (Threshold learning empty)~~ → **FALSE**: `engine.py:1397-1472` implements full EMA-based threshold adjustment
- ~~Issue #9 (Effectiveness no feedback)~~ → **PARTIAL**: Scoring feeds into threshold learning via `engine.py:1437-1441`. The `get_architecture_weights()` is only used for logging, not routing — but the feedback loop exists through thresholds.

**7 REAL issues remain. Ordered by risk:**

---

### Task 1: Bounded Tick History (CRITICAL — OOM fix)

**Files:**
- Modify: `cogniarch/simulation/engine.py:77-83`
- Test: `tests/test_engine_history_bounded.py`

**Context:** `SimulationState.history` is `list[TickRecord]` that appends forever. Only `history[-1]` is ever accessed (by reflection.py:46, renderer.py:75, llm_endpoint.py:496). 50K ticks × 50 agents → OOM.

**Step 1: Write failing test**

```python
# tests/test_engine_history_bounded.py
"""Tests for bounded tick history to prevent OOM."""
from collections import deque
from cogniarch.simulation.engine import SimulationState


def test_history_is_bounded():
    """SimulationState.history should be a deque with maxlen."""
    state = SimulationState()
    assert isinstance(state.history, deque)
    assert state.history.maxlen is not None
    assert state.history.maxlen <= 100  # reasonable upper bound


def test_history_drops_old_entries():
    """History should drop oldest entries when full."""
    state = SimulationState()
    maxlen = state.history.maxlen

    # Fill beyond capacity
    for i in range(maxlen + 50):
        state.history.append({"tick": i})  # Mock TickRecord

    assert len(state.history) == maxlen
    # Oldest should be dropped
    assert state.history[0]["tick"] == 50
    assert state.history[-1]["tick"] == maxlen + 49
```

**Step 2: Run test — expect FAIL** (history is still a list)

Run: `pytest tests/test_engine_history_bounded.py -v`

**Step 3: Fix implementation**

In `cogniarch/simulation/engine.py`, change:
```python
# Line 1 area: add import
from collections import deque

# Lines 77-83: change history field
@dataclass
class SimulationState:
    """Current state of the simulation."""
    tick: int = 0
    day: int = 0
    time_of_day: str = "dawn"
    history: deque = field(default_factory=lambda: deque(maxlen=50))
```

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_engine_history_bounded.py -v`

**Step 5: Run full test suite to check no regressions**

Run: `pytest tests/ -x -q`

**Step 6: Commit**

```bash
git add cogniarch/simulation/engine.py tests/test_engine_history_bounded.py
git commit -m "fix: bound SimulationState.history to deque(maxlen=50) to prevent OOM"
```

---

### Task 2: Configuration Validation (HIGH — prevents silent bad inputs)

**Files:**
- Modify: `cogniarch/config.py`
- Test: `tests/test_config_validation.py`

**Context:** 13 critical config fields accept any value including negative, zero, or absurdly large. Only `api_port`, `live_port`, and `agent_architectures` are validated. Pydantic `Field(ge=, le=)` is the idiomatic solution.

**Step 1: Write failing tests**

```python
# tests/test_config_validation.py
"""Tests for configuration field validation."""
import pytest
from pydantic import ValidationError
from cogniarch.config import SimulationConfig


class TestWorldValidation:
    def test_rejects_zero_world_width(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_width=0)

    def test_rejects_negative_world_width(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_width=-5)

    def test_rejects_zero_world_height(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_height=0)

    def test_accepts_valid_world_dimensions(self):
        config = SimulationConfig(world_width=16, world_height=16)
        assert config.world_width == 16


class TestAgentValidation:
    def test_rejects_zero_agents(self):
        with pytest.raises(ValidationError):
            SimulationConfig(num_agents=0)

    def test_rejects_negative_agents(self):
        with pytest.raises(ValidationError):
            SimulationConfig(num_agents=-1)

    def test_accepts_valid_num_agents(self):
        config = SimulationConfig(num_agents=10, agent_archetypes=["survivalist"] * 10)
        assert config.num_agents == 10


class TestDecayRateValidation:
    def test_rejects_negative_hunger_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(hunger_decay=-0.1)

    def test_rejects_negative_thirst_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(thirst_decay=-0.5)

    def test_rejects_negative_energy_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(energy_decay=-0.1)


class TestEvolutionValidation:
    def test_rejects_negative_mutation_rate(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_rate=-0.1)

    def test_rejects_mutation_rate_above_one(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_rate=1.5)

    def test_rejects_negative_mutation_magnitude(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_magnitude=-0.1)


class TestResourceValidation:
    def test_rejects_negative_regen_rate(self):
        with pytest.raises(ValidationError):
            SimulationConfig(resource_regen_rate=-0.1)


class TestTickValidation:
    def test_rejects_zero_max_ticks(self):
        with pytest.raises(ValidationError):
            SimulationConfig(max_ticks=0)

    def test_rejects_negative_max_ticks(self):
        with pytest.raises(ValidationError):
            SimulationConfig(max_ticks=-10)


class TestLLMValidation:
    def test_rejects_negative_timeout(self):
        with pytest.raises(ValidationError):
            SimulationConfig(llm_timeout=-5.0)

    def test_accepts_zero_timeout_as_no_timeout(self):
        config = SimulationConfig(llm_timeout=0)
        assert config.llm_timeout == 0
```

**Step 2: Run test — expect FAIL**

Run: `pytest tests/test_config_validation.py -v`

**Step 3: Add Field validators to config.py**

```python
# In cogniarch/config.py, replace unvalidated fields with:

# World
world_width: int = Field(default=32, ge=1, le=1024)
world_height: int = Field(default=32, ge=1, le=1024)
seed: int = 42

# Agent needs decay per tick
hunger_decay: float = Field(default=0.35, ge=0.0)
thirst_decay: float = Field(default=0.4, ge=0.0)
energy_decay: float = Field(default=0.3, ge=0.0)

# Resource regen
resource_regen_rate: float = Field(default=0.1, ge=0.0)

# Tick
ticks_per_day: int = Field(default=24, ge=1)
max_ticks: int = Field(default=5000, ge=1)

# Agent vision
vision_radius: int = Field(default=5, ge=1)

# Multi-agent
num_agents: int = Field(default=5, ge=1, le=200)

# Evolution
mutation_rate: float = Field(default=0.05, ge=0.0, le=1.0)
mutation_magnitude: float = Field(default=0.1, ge=0.0, le=1.0)

# LLM
llm_timeout: float = Field(default=30.0, ge=0.0)
```

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_config_validation.py -v`

**Step 5: Run full suite**

Run: `pytest tests/ -x -q`

**Step 6: Commit**

```bash
git add cogniarch/config.py tests/test_config_validation.py
git commit -m "fix: add Pydantic Field validators for 13 critical config fields"
```

---

### Task 3: API Job Dictionary Cleanup (HIGH — server OOM)

**Files:**
- Modify: `cogniarch/api/runner_service.py`
- Test: `tests/test_runner_service_cleanup.py`

**Context:** `self._jobs` dict in RunnerService never cleans up completed experiments. Long-running API servers accumulate results indefinitely.

**Step 1: Write failing test**

```python
# tests/test_runner_service_cleanup.py
"""Tests for job dictionary cleanup in RunnerService."""
from cogniarch.api.runner_service import RunnerService, ExperimentJob


def test_jobs_dict_has_max_size():
    """Completed jobs should be pruned when limit exceeded."""
    service = RunnerService()

    # Add many completed jobs
    for i in range(250):
        job = ExperimentJob(
            experiment_id=f"exp_{i:04d}",
            status="completed",
        )
        with service._lock:
            service._jobs[job.experiment_id] = job

    # Trigger cleanup
    service._prune_completed_jobs()

    # Should be pruned to max
    assert len(service._jobs) <= service._max_completed_jobs


def test_running_jobs_not_pruned():
    """Running jobs should never be pruned."""
    service = RunnerService()

    # Add mix of running and completed
    for i in range(100):
        job = ExperimentJob(
            experiment_id=f"exp_{i:04d}",
            status="completed" if i < 90 else "running",
        )
        with service._lock:
            service._jobs[job.experiment_id] = job

    service._prune_completed_jobs()

    # All running jobs preserved
    running = [j for j in service._jobs.values() if j.status == "running"]
    assert len(running) == 10
```

**Step 2: Run test — expect FAIL**

Run: `pytest tests/test_runner_service_cleanup.py -v`

**Step 3: Add cleanup to RunnerService**

Add to `RunnerService.__init__`:
```python
self._max_completed_jobs: int = 100
```

Add method:
```python
def _prune_completed_jobs(self) -> None:
    """Remove oldest completed jobs if exceeding max."""
    with self._lock:
        completed = [
            (eid, job) for eid, job in self._jobs.items()
            if job.status in ("completed", "failed")
        ]
        if len(completed) <= self._max_completed_jobs:
            return
        # Sort by experiment_id (approximates creation order)
        completed.sort(key=lambda x: x[0])
        to_remove = len(completed) - self._max_completed_jobs
        for eid, _ in completed[:to_remove]:
            del self._jobs[eid]
```

Call `self._prune_completed_jobs()` at end of `_run_experiment` (after setting status).

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_runner_service_cleanup.py -v`

**Step 5: Commit**

```bash
git add cogniarch/api/runner_service.py tests/test_runner_service_cleanup.py
git commit -m "fix: prune completed jobs in RunnerService to prevent unbounded growth"
```

---

### Task 4: API Simulate Endpoint + WebSocket (HIGH — enables remote use)

**Files:**
- Modify: `cogniarch/api/app.py`
- Test: `tests/test_api_simulate.py`

**Context:** API can only run pre-defined experiments via ExperimentRunner. No way to start an ad-hoc simulation or stream live data. `SimulationEngine` is never imported. `realtime.py` has WebSocket support but API doesn't expose it.

**Step 1: Write failing test**

```python
# tests/test_api_simulate.py
"""Tests for ad-hoc simulation endpoint."""
import pytest
from unittest.mock import patch, MagicMock

try:
    from httpx import AsyncClient, ASGITransport
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

pytestmark = pytest.mark.skipif(not HAS_HTTPX, reason="httpx not installed")


@pytest.fixture
def app():
    from cogniarch.api.app import app
    return app


@pytest.mark.asyncio
async def test_simulate_endpoint_exists(app):
    """POST /simulate should exist and accept config."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/simulate",
            json={"num_agents": 3, "max_ticks": 10, "seed": 42},
        )
    # Should return 200 or 202, not 404 or 405
    assert response.status_code in (200, 202)


@pytest.mark.asyncio
async def test_simulate_returns_summary(app):
    """Simulate endpoint should return tick count and agent data."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/simulate",
            json={"num_agents": 2, "max_ticks": 5, "seed": 1},
        )
    data = response.json()
    assert "ticks_completed" in data
    assert "agents_alive" in data
    assert data["ticks_completed"] <= 5
```

**Step 2: Run test — expect FAIL (404)**

Run: `pytest tests/test_api_simulate.py -v`

**Step 3: Add /simulate endpoint to app.py**

Add to `cogniarch/api/app.py`:
```python
from pydantic import BaseModel

class SimulateRequest(BaseModel):
    num_agents: int = 5
    max_ticks: int = 100
    seed: int = 42
    world_width: int = 32
    world_height: int = 32
    default_architecture: str = "reactive"

class SimulateResponse(BaseModel):
    ticks_completed: int
    agents_alive: int
    agents_dead: int
    seed: int
    metrics: dict

@app.post("/simulate", response_model=SimulateResponse)
async def simulate(request: SimulateRequest):
    """Run an ad-hoc simulation and return summary."""
    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    config = SimulationConfig(
        num_agents=request.num_agents,
        max_ticks=request.max_ticks,
        seed=request.seed,
        world_width=request.world_width,
        world_height=request.world_height,
        default_architecture=request.default_architecture,
        agent_archetypes=["survivalist"] * request.num_agents,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    while not engine.is_over():
        engine.step_all()

    return SimulateResponse(
        ticks_completed=engine.state.tick,
        agents_alive=engine.registry.count_living,
        agents_dead=engine.registry.count_dead,
        seed=config.seed,
        metrics=engine.metrics_collector.summary(),
    )
```

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_api_simulate.py -v`

**Step 5: Commit**

```bash
git add cogniarch/api/app.py tests/test_api_simulate.py
git commit -m "feat: add /simulate endpoint for ad-hoc simulation runs via API"
```

---

### Task 5: Static Dashboard Enriched Data (MEDIUM — lenses get proper data)

**Files:**
- Modify: `cogniarch/visualization/dashboard.py`
- Modify: `cogniarch/trajectory/schema.py` (check available fields)
- Test: `tests/test_dashboard_enriched.py`

**Context:** Static dashboard `_compact_tick_data()` only sends basic fields (pos, alive, needs, action, inventory, monologue, intention, cultural). The JS lenses for social, cognitive, and temporal need trust data, SRIE pipeline data, metacognition, ToM, and coalition data — all available in `AgentSnapshot` but not serialized.

**Step 1: Check AgentSnapshot schema for available fields**

Read: `cogniarch/trajectory/schema.py` — identify all fields available

**Step 2: Write failing test**

```python
# tests/test_dashboard_enriched.py
"""Tests that dashboard includes enriched data for all lenses."""
from unittest.mock import MagicMock
from cogniarch.visualization.dashboard import DashboardGenerator


def _make_snapshot(**kwargs):
    """Create a mock AgentSnapshot with defaults."""
    defaults = {
        "agent_id": "a1",
        "agent_name": "Agent-1",
        "archetype": "survivalist",
        "tick": 0,
        "position": [5, 5],
        "alive": True,
        "hunger": 80.0,
        "thirst": 75.0,
        "energy": 90.0,
        "health": 100.0,
        "action_type": "move",
        "action_succeeded": True,
        "inventory": {},
        "internal_monologue": "exploring",
        "intention": {"primary_goal": "explore"},
        # Cognitive lens fields
        "sensation_summary": "2 agents, 3 resources visible",
        "reflection_threat": 0.3,
        "reflection_opportunity": 0.6,
        # Social lens fields
        "social_relationships": {"a2": {"trust": 0.8, "interaction_count": 5}},
        "coalition_id": None,
        # Cultural fields
        "cultural_learning_style": None,
        "cultural_group_id": -1,
        "cultural_repertoire": {},
        "transmission_events_this_tick": 0,
    }
    defaults.update(kwargs)
    snap = MagicMock()
    for k, v in defaults.items():
        setattr(snap, k, v)
    return snap


def test_compact_tick_data_includes_cognitive_fields():
    """Cognitive lens needs sensation/reflection summaries."""
    snap = _make_snapshot(
        sensation_summary="3 agents visible",
        reflection_threat=0.7,
        reflection_opportunity=0.4,
    )
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "cognitive" in agent_data
    assert agent_data["cognitive"]["threat"] == 0.7
    assert agent_data["cognitive"]["opportunity"] == 0.4


def test_compact_tick_data_includes_social_fields():
    """Social lens needs relationship data."""
    snap = _make_snapshot(
        social_relationships={"a2": {"trust": 0.9, "interaction_count": 3}},
    )
    dataset = MagicMock()
    dataset.agent_snapshots = [snap]
    dataset.emergence_events = []

    gen = DashboardGenerator(dataset)
    ticks = gen._compact_tick_data()

    agent_data = ticks[0][0]
    assert "social" in agent_data
    assert "a2" in agent_data["social"]
```

**Step 3: Enrich `_compact_tick_data()` in dashboard.py**

Add cognitive, social, and plan data blocks alongside the existing cultural block, guarded by `hasattr` / truthy checks so missing fields don't break backward compat.

```python
# After the cultural block in _compact_tick_data():

# Cognitive data (optional — for cognitive lens)
if hasattr(snap, "reflection_threat") and snap.reflection_threat is not None:
    compact["cognitive"] = {
        "sensation": getattr(snap, "sensation_summary", ""),
        "threat": round(snap.reflection_threat, 2),
        "opportunity": round(getattr(snap, "reflection_opportunity", 0), 2),
    }

# Social data (optional — for social lens)
if hasattr(snap, "social_relationships") and snap.social_relationships:
    compact["social"] = snap.social_relationships
```

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_dashboard_enriched.py -v`

**Step 5: Commit**

```bash
git add cogniarch/visualization/dashboard.py tests/test_dashboard_enriched.py
git commit -m "feat: enrich static dashboard data for cognitive and social lenses"
```

---

### Task 6: LLM Strategy Error Visibility (MEDIUM — users know when LLM breaks)

**Files:**
- Modify: `cogniarch/cognition/strategies/llm.py:158-162, 264-270`
- Test: `tests/test_llm_error_visibility.py`

**Context:** Two issues:
1. Line 160-162: `except Exception` logs at WARNING with no detail — users can't diagnose auth failures, rate limits, or network errors
2. Line 266-270: First-call network errors are misdiagnosed as "prefill not supported", permanently disabling prefill when the real issue is transient

**Step 1: Write failing test**

```python
# tests/test_llm_error_visibility.py
"""Tests for LLM error visibility and correct diagnosis."""
import logging
from unittest.mock import MagicMock, patch
from cogniarch.cognition.strategies.llm import LLMStrategy
from cogniarch.awareness.types import Sensation, Reflection


def _make_sensation():
    return Sensation(
        tick=5,
        own_position=(5, 5),
        own_needs={"hunger": 80, "thirst": 75, "energy": 90, "health": 100},
        own_traits={"cooperation_tendency": 0.5, "curiosity": 0.5, "risk_tolerance": 0.5,
                     "resource_sharing": 0.5, "aggression": 0.5, "sociability": 0.5},
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
        incoming_messages=[],
    )


def _make_reflection():
    return Reflection(
        threat_level=0.3,
        opportunity_score=0.5,
        affordances=[],
        urgent_need=None,
        need_trends={},
        last_action_succeeded=True,
    )


def test_llm_failure_logs_exception_type(caplog):
    """LLM failures should log the specific exception type and message."""
    strategy = LLMStrategy(base_url="http://fake:1234/v1", call_interval=1)
    strategy._prefill_supported = False  # Skip prefill path

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = ConnectionError("Connection refused")
    strategy._client = mock_client

    with caplog.at_level(logging.WARNING):
        result = strategy.form_intention(_make_sensation(), _make_reflection())

    # Should log the actual exception info
    assert any("ConnectionError" in record.message or "Connection refused" in record.message
               for record in caplog.records), (
        f"Expected exception details in log, got: {[r.message for r in caplog.records]}"
    )


def test_network_error_not_misdiagnosed_as_prefill():
    """Network errors should not permanently disable prefill."""
    strategy = LLMStrategy(base_url="http://fake:1234/v1", call_interval=1)
    assert strategy._prefill_supported is None  # untested

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = ConnectionError("Connection refused")
    strategy._client = mock_client

    # First call with network error
    strategy.form_intention(_make_sensation(), _make_reflection())

    # Prefill should still be untested (None), not permanently disabled (False)
    # A network error is not evidence that prefill is unsupported
    assert strategy._prefill_supported is not False, (
        "Network error should not disable prefill — only API rejection should"
    )
```

**Step 2: Run test — expect FAIL**

Run: `pytest tests/test_llm_error_visibility.py -v`

**Step 3: Fix LLM strategy error handling**

In `llm.py` line 158-162, change:
```python
try:
    return self._llm_form_intention(sensation, reflection, tier)
except Exception as exc:
    logger.warning("LLM intention failed (%s: %s), using fallback", type(exc).__name__, exc)
    return self._fallback.form_intention(sensation, reflection)
```

In `llm.py` lines 252-270, distinguish API rejection from network error:
```python
if self._prefill_supported is not False:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages
            + [{"role": "assistant", "content": '{"goal": "'}],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        self._prefill_supported = True
        text = '{"goal": "' + (response.choices[0].message.content or "")
        return self._parse_to_intention(text, sensation)
    except Exception as exc:
        exc_name = type(exc).__name__
        # Only disable prefill for API-level rejections, not network errors
        if self._prefill_supported is None and not isinstance(
            exc, (ConnectionError, TimeoutError, OSError)
        ):
            logger.info("Prefill not supported by endpoint (%s), disabling", exc_name)
            self._prefill_supported = False
        elif isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            logger.warning("Network error during prefill attempt (%s: %s), will retry", exc_name, exc)
            raise  # Let outer handler catch and fallback
        # Fall through to no-prefill path
```

**Step 4: Run test — expect PASS**

Run: `pytest tests/test_llm_error_visibility.py -v`

**Step 5: Run existing LLM tests**

Run: `pytest tests/ -k "llm" -v`

**Step 6: Commit**

```bash
git add cogniarch/cognition/strategies/llm.py tests/test_llm_error_visibility.py
git commit -m "fix: log specific exception types in LLM strategy, don't misdiagnose network errors as prefill rejection"
```

---

### Task 7: Full Test Suite + Lint + Type Check

**Files:** None — verification only

**Step 1: Run full test suite**

Run: `pytest tests/ -v --tb=short`

**Step 2: Run linter**

Run: `ruff check cogniarch/ tests/`

**Step 3: Run formatter check**

Run: `ruff format --check cogniarch/ tests/`

**Step 4: Run type checker**

Run: `mypy cogniarch/ --ignore-missing-imports`

**Step 5: Fix any failures from steps 1-4**

**Step 6: Final commit if any fixes needed**

```bash
git commit -m "fix: address lint/type issues from critical fixes"
```

---

## Summary Table

| Task | Issue | Severity | Risk | Est. Time |
|------|-------|----------|------|-----------|
| 1 | Unbounded tick history OOM | CRITICAL | High | 10 min |
| 2 | Config validation gaps | HIGH | Medium | 15 min |
| 3 | API job dict unbounded | HIGH | Medium | 15 min |
| 4 | API missing /simulate endpoint | HIGH | Low | 20 min |
| 5 | Static dashboard missing lens data | MEDIUM | Low | 15 min |
| 6 | LLM silent error swallowing | MEDIUM | Medium | 15 min |
| 7 | Verification pass | — | — | 10 min |

**Total estimated: ~1.5 hours**
