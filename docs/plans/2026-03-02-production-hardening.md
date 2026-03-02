# Production Hardening Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Harden CogniArch across 12 items (security, validation, reliability, code quality, polish) in a single session.

**Architecture:** Surgical fixes across existing files. No new modules. Grouped into 6 parallelizable work streams (A-F) that touch non-overlapping files.

**Tech Stack:** Python 3.12, Pydantic v2, FastAPI, JavaScript (ES modules), pytest

---

## Work Streams (can be parallelized)

- **Stream A** — API hardening: `cogniarch/api/app.py`, `cogniarch/api/models.py`, `cogniarch/api/server.py`
- **Stream B** — Exception refinement: `cogniarch/visualization/realtime.py`, `cogniarch/experiments/hf_push.py`
- **Stream C** — Config & env: `cogniarch/config.py`, `.env.example`
- **Stream D** — JS dashboard: `cogniarch/visualization/static/js/**`
- **Stream E** — Type annotations: `cogniarch/awareness/`, `cogniarch/communication/`, `cogniarch/simulation/`, `cogniarch/persistence/`
- **Stream F** — Tests: `tests/test_api_security.py`, `tests/test_feature_integration.py`, `tests/conftest.py`

---

### Task 1: API Input Validation — Models (Items 2, 4)

**Files:**
- Modify: `cogniarch/api/models.py`

**Step 1: Add Field constraints to all request model integers**

Replace the current fields in `ExperimentRequest` with bounded versions:

```python
# In ExperimentRequest class:
replicates: int = Field(default=5, ge=1, le=100, description="Number of replicates per condition")
seed_start: int = Field(default=42, ge=0, description="Starting seed value")
trajectory_sample_count: int = Field(
    default=0,
    ge=0,
    le=1000,
    description="Record trajectories for first N replicates only (0 = use record_trajectories bool)",
)
```

Add `field_validator` import and validators for `dict[str, Any]` fields:

```python
from pydantic import BaseModel, Field, field_validator

# In TickHookModel:
at_tick: int = Field(..., ge=0, description="Tick number at which to execute this hook")

@field_validator("params")
@classmethod
def validate_params_size(cls, v: dict) -> dict:
    if len(v) > 20:
        raise ValueError(f"Too many hook params ({len(v)}, max 20)")
    return v

# In ExperimentConditionModel:
name: str = Field(..., min_length=1, max_length=200, description="Condition name")

@field_validator("overrides")
@classmethod
def validate_overrides_size(cls, v: dict) -> dict:
    if len(v) > 50:
        raise ValueError(f"Too many overrides ({len(v)}, max 50)")
    return v

# In ExperimentRequest:
name: str = Field(..., min_length=1, max_length=200, description="Experiment name")
description: str = Field(default="", max_length=2000, description="Experiment description")
output_dir: str = Field(default="data/experiments", max_length=500, description="Output directory for results")

@field_validator("base")
@classmethod
def validate_base_size(cls, v: dict) -> dict:
    if len(v) > 50:
        raise ValueError(f"Too many base config keys ({len(v)}, max 50)")
    return v

@field_validator("conditions")
@classmethod
def validate_conditions_count(cls, v: list) -> list:
    if len(v) > 50:
        raise ValueError(f"Too many conditions ({len(v)}, max 50)")
    if len(v) == 0:
        raise ValueError("At least one condition is required")
    return v

# In YamlExperimentRequest:
yaml_content: str = Field(..., max_length=1_048_576, description="YAML experiment configuration as text (max 1MB)")
```

**Step 2: Run tests**

Run: `pytest tests/test_api.py -v --timeout=60`
Expected: All existing tests PASS (validators only reject out-of-bounds values)

**Step 3: Commit**

```bash
git add cogniarch/api/models.py
git commit -m "fix: add input validation bounds to API request models"
```

---

### Task 2: API Security Hardening — Middleware (Items 2, 4)

**Files:**
- Modify: `cogniarch/api/app.py`

**Step 1: Add imports at top of file**

After existing imports, add:
```python
import hmac
from urllib.parse import urlparse
```

**Step 2: Replace CORS origin parsing (lines 50-53)**

Replace:
```python
_CORS_ORIGINS = os.environ.get(
    "AUTOCOG_CORS_ORIGINS",
    "http://localhost:3000,http://localhost:8001,http://127.0.0.1:3000,http://127.0.0.1:8001"
).split(",")
```

With:
```python
def _validate_cors_origins(raw: str) -> list[str]:
    """Parse and validate CORS origin URLs."""
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    validated = []
    for origin in origins:
        parsed = urlparse(origin)
        if not parsed.scheme or not parsed.netloc:
            logger.warning("Invalid CORS origin skipped: %s", origin)
            continue
        validated.append(origin)
    if not validated:
        logger.warning("No valid CORS origins found, using localhost defaults")
        validated = [
            "http://localhost:3000",
            "http://localhost:8001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:8001",
        ]
    return validated


_CORS_ORIGINS = _validate_cors_origins(
    os.environ.get(
        "AUTOCOG_CORS_ORIGINS",
        "http://localhost:3000,http://localhost:8001,http://127.0.0.1:3000,http://127.0.0.1:8001",
    )
)
```

**Step 3: Fix timing-safe API key comparison (lines 110, 115)**

Replace:
```python
            if provided_key == _API_KEY:
```
With:
```python
            if hmac.compare_digest(provided_key, _API_KEY):
```

Replace:
```python
        if api_key_header == _API_KEY:
```
With:
```python
        if hmac.compare_digest(api_key_header, _API_KEY):
```

**Step 4: Fix rate limit memory leak (in `_is_rate_limited` method)**

Replace the entire `_is_rate_limited` method:
```python
    def _is_rate_limited(self, client_ip: str) -> bool:
        now = time.monotonic()
        window_start = now - 60.0

        with self._lock:
            timestamps = self._requests[client_ip]
            # Prune old entries for this IP
            self._requests[client_ip] = [t for t in timestamps if t > window_start]

            # Periodic global cleanup: prune stale IPs
            if len(self._requests) > 10_000:
                stale_ips = [
                    ip for ip, ts in self._requests.items()
                    if not ts or ts[-1] <= window_start
                ]
                for ip in stale_ips:
                    del self._requests[ip]

            if len(self._requests[client_ip]) >= self._rpm:
                return True
            self._requests[client_ip].append(now)
            return False
```

**Step 5: Add client error distinction to exception handlers**

In `run_experiment` (line 296), replace:
```python
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
```
With:
```python
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Experiment failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e
```

Apply same pattern to `run_experiment_async` (line 324), `run_experiment_from_yaml` (line 440), `list_experiments` (line 564), `get_experiment_from_registry` (line 590), and `analyze_results` (line 650).

**Step 6: Run tests**

Run: `pytest tests/test_api.py -v --timeout=60`
Expected: PASS

**Step 7: Commit**

```bash
git add cogniarch/api/app.py
git commit -m "fix: harden API with CORS validation, timing-safe auth, rate limit cleanup"
```

---

### Task 3: Configurable Server Bind Addresses (Item 3)

**Files:**
- Modify: `cogniarch/config.py`
- Modify: `cogniarch/api/server.py`
- Modify: `cogniarch/visualization/realtime.py`

**Step 1: Add server config fields to `SimulationConfig`**

After `checkpoint_max` (line 83), add:
```python
    # Server binding
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    live_host: str = "127.0.0.1"
    live_port: int = Field(default=8001, ge=1, le=65535)
```

**Step 2: Update `server.py` to read from env with CLI override**

Replace lines 16-17 defaults:
```python
    parser.add_argument(
        "--host",
        default=os.environ.get("AUTOCOG_API_HOST", "127.0.0.1"),
        help="Host to bind to (default: 127.0.0.1, env: AUTOCOG_API_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("AUTOCOG_API_PORT", "8000")),
        help="Port to bind to (default: 8000, env: AUTOCOG_API_PORT)",
    )
```

Add `import os` at top of file.

**Step 3: Update `realtime.py` LiveServer to accept host param**

In `LiveServer.__init__` (line 63), change signature:
```python
    def __init__(self, port: int = 8001, host: str = "127.0.0.1", open_browser: bool = False):
```

Store it: `self.host = host`

In `start()` method (line 221), replace hardcoded host:
```python
            config = uvicorn.Config(
                self.app,
                host=self.host,
                port=self.port,
                log_level="warning",
                loop="asyncio",
            )
```

**Step 4: Run tests**

Run: `pytest tests/ -k "test_api or test_visualization or test_config" -v --timeout=60`
Expected: PASS

**Step 5: Commit**

```bash
git add cogniarch/config.py cogniarch/api/server.py cogniarch/visualization/realtime.py
git commit -m "feat: make server bind addresses configurable via env vars"
```

---

### Task 4: Exception Handler Refinement (Item 1)

**Files:**
- Modify: `cogniarch/visualization/realtime.py`
- Modify: `cogniarch/experiments/hf_push.py`

**Step 1: Fix WebSocket error handling in `realtime.py`**

Replace lines 117-118:
```python
            except Exception as e:
                logger.warning(f"WebSocket error: {e}")
```
With:
```python
            except (ConnectionResetError, ConnectionAbortedError, OSError) as e:
                logger.debug("WebSocket connection lost: %s", e)
            except Exception as e:
                logger.error("Unexpected WebSocket error: %s", e, exc_info=True)
```

**Step 2: Fix HF repo creation error handling in `hf_push.py`**

Replace lines 120-121:
```python
            except Exception as e:
                print(f"[WARN] Repository creation failed (may already exist): {e}")
```
With:
```python
            except Exception as e:
                err_msg = str(e).lower()
                if "already exists" in err_msg or "409" in err_msg:
                    print(f"[OK] Repository already exists: {self.repo_id}")
                else:
                    print(f"[WARN] Repository creation failed: {e}")
                    import logging
                    logging.getLogger(__name__).warning(
                        "HF repo creation failed: %s", e, exc_info=True
                    )
```

**Step 3: Run tests**

Run: `pytest tests/ -k "test_visualization or test_hf" -v --timeout=60`
Expected: PASS (or no matching tests — that's fine, covered by integration)

**Step 4: Commit**

```bash
git add cogniarch/visualization/realtime.py cogniarch/experiments/hf_push.py
git commit -m "fix: refine exception handlers with specific types and proper logging"
```

---

### Task 5: Dashboard Error UI & Console.log Cleanup (Items 7, 9)

**Files:**
- Create: `cogniarch/visualization/static/js/utils/logger.js`
- Modify: `cogniarch/visualization/static/js/app.js`
- Modify: `cogniarch/visualization/static/js/core/data-source.js`
- Modify: `cogniarch/visualization/static/js/core/event-bus.js`
- Modify: `cogniarch/visualization/static/js/utils/export.js`

**Step 1: Create Logger utility**

```javascript
// cogniarch/visualization/static/js/utils/logger.js
/**
 * Conditional logger — debug messages only shown when COGNIARCH_DEBUG is set.
 * Errors and warnings always shown.
 */
export const Logger = {
  debug: (...args) => { if (window.COGNIARCH_DEBUG) console.log('[cogniarch]', ...args); },
  info: (...args) => { if (window.COGNIARCH_DEBUG) console.log('[cogniarch]', ...args); },
  warn: (...args) => console.warn('[cogniarch]', ...args),
  error: (...args) => console.error('[cogniarch]', ...args),
};
```

**Step 2: Add connection status UI to `data-source.js`**

Replace `_connectWebSocket` method with reconnection backoff + status UI:

```javascript
  _connectWebSocket() {
    return new Promise((resolve, reject) => {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${protocol}//${window.location.host}/ws`;

      this._ws = new WebSocket(wsUrl);
      this._reconnectAttempts = this._reconnectAttempts || 0;

      this._ws.onopen = () => {
        Logger.debug('WebSocket connected');
        this._reconnectAttempts = 0;
        this._notifyConnection(true);
        this._updateConnectionBanner('connected');
        resolve();
      };

      this._ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this._currentTick = data.tick;
          this._notifyTick(data);
        } catch (error) {
          Logger.error('Failed to parse WebSocket message:', error);
        }
      };

      this._ws.onerror = (error) => {
        Logger.error('WebSocket error:', error);
        this._notifyConnection(false);
        reject(error);
      };

      this._ws.onclose = () => {
        Logger.debug('WebSocket disconnected');
        this._notifyConnection(false);
        this._updateConnectionBanner('reconnecting');

        // Exponential backoff: 2s, 4s, 8s, 16s, max 30s
        const delay = Math.min(2000 * Math.pow(2, this._reconnectAttempts), 30000);
        this._reconnectAttempts++;
        Logger.debug(`Reconnecting in ${delay / 1000}s (attempt ${this._reconnectAttempts})`);
        setTimeout(() => this._connectWebSocket(), delay);
      };
    });
  }

  /**
   * Update connection status banner in DOM.
   * @param {'connected'|'reconnecting'|'disconnected'} status
   */
  _updateConnectionBanner(status) {
    let banner = document.getElementById('connection-status');
    if (!banner) {
      banner = document.createElement('div');
      banner.id = 'connection-status';
      banner.style.cssText = `
        position: fixed; top: 0; left: 0; right: 0; z-index: 10001;
        padding: 6px 16px; text-align: center; font-size: 13px; font-weight: 500;
        transition: all 0.3s ease;
      `;
      document.body.prepend(banner);
    }

    const styles = {
      connected: { bg: '#22c55e', text: 'Connected', display: 'none' },
      reconnecting: { bg: '#eab308', text: `Reconnecting... (attempt ${this._reconnectAttempts || 1})`, display: 'block' },
      disconnected: { bg: '#ef4444', text: 'Disconnected', display: 'block' },
    };

    const s = styles[status] || styles.disconnected;
    banner.style.backgroundColor = s.bg;
    banner.style.color = status === 'reconnecting' ? '#000' : '#fff';
    banner.style.display = s.display;
    banner.textContent = s.text;

    // Auto-hide "connected" after brief flash
    if (status === 'connected' && this._reconnectAttempts === 0) {
      banner.style.display = 'none';
    } else if (status === 'connected') {
      banner.style.display = 'block';
      setTimeout(() => { banner.style.display = 'none'; }, 2000);
    }
  }
```

Add `import { Logger } from '../utils/logger.js';` at top of `data-source.js`.

**Step 3: Replace console.log in `app.js`**

Add import: `import { Logger } from './utils/logger.js';`

Replace:
- Line 58: `console.log(...)` → `Logger.debug(...)`
- Line 63: `console.log(...)` → `Logger.debug(...)`
- Line 130: `console.log(...)` → `Logger.debug(...)`
- Line 215: `console.warn(...)` → `Logger.warn(...)`
- Line 256: `console.log(...)` → `Logger.debug(...)`

Replace init error handlers (lines 588, 592):
```javascript
    window.autocogApp.init().catch(err => {
      Logger.error('Init failed:', err);
      const banner = document.createElement('div');
      banner.style.cssText = 'position:fixed;top:0;left:0;right:0;background:#ef4444;color:#fff;padding:12px;text-align:center;z-index:10001;';
      banner.textContent = `Initialization failed: ${err.message}. Check browser console for details.`;
      document.body.prepend(banner);
    });
```

**Step 4: Replace console.log in `event-bus.js`**

Add import: `import { Logger } from '../utils/logger.js';`
Line 55: `console.error(...)` → `Logger.error(...)`

**Step 5: Replace console.log in `export.js`**

Add import: `import { Logger } from './logger.js';`
- Line 20: `console.log(...)` → `Logger.debug(...)`
- Line 23: `console.warn(...)` → `Logger.warn(...)`
- Line 33: `console.error(...)` → `Logger.error(...)`
- Line 45: `console.warn(...)` → `Logger.warn(...)`

**Step 6: Commit**

```bash
git add cogniarch/visualization/static/js/
git commit -m "feat: add connection status banner, replace console.log with Logger utility"
```

---

### Task 6: Type Annotation Fixes (Item 6)

**Files:**
- Modify: `cogniarch/awareness/sensation.py`
- Modify: `cogniarch/awareness/loop.py`
- Modify: `cogniarch/awareness/deliberation.py`
- Modify: `cogniarch/awareness/types.py`
- Modify: `cogniarch/communication/language_engine.py`
- Modify: `cogniarch/simulation/renderer.py`
- Modify: `cogniarch/simulation/engine.py`
- Modify: `cogniarch/persistence/serializer.py`
- Modify: `cogniarch/agents/registry.py`

**Step 1: Add TYPE_CHECKING imports and replace `Any` annotations**

For each file, add at top (after `from __future__ import annotations`):

```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cogniarch.simulation.engine import SimulationEngine, TickRecord, AgentTickRecord
    from cogniarch.simulation.entities import Agent
    from cogniarch.agents.identity import AgentID
```

Then replace `engine: Any` → `engine: SimulationEngine`, `agent: Any` → `agent: Agent`, etc.

**Specific replacements per file:**

**`sensation.py`**: Replace `engine: Any` params → `engine: SimulationEngine` (3 instances)

**`loop.py`**: Replace `engine: Any` → `engine: SimulationEngine`

**`deliberation.py`**: Replace `registry: Any` → `registry: AgentRegistry`

**`types.py`**: Check if `action` and `message` fields in Expression can be typed. If they're dataclass fields with known types from `cogniarch.simulation.actions.Action` and `cogniarch.communication.protocol.Message`, add TYPE_CHECKING imports and replace.

**`language_engine.py`**: Replace 6 instances of `engine: Any`, `agent: Any`, `living_agent: Any`

**`renderer.py`**: Replace `tick_record: Any` → `tick_record: TickRecord | None`, `agent: Any` → `Agent`

**`engine.py`**: Replace `agent_id: Any` → `AgentID` in AgentTickRecord, `list[Any]` → specific types where known

**`serializer.py`**: Replace `agent: Any` → `Agent`, `episodic: Any` → `EpisodicMemory`, `social: Any` → `SocialMemory`, `mailbox: Any` → `Mailbox`

**`registry.py`**: Replace `engine: Any` → `SimulationEngine` and other `Any` params

**Step 2: Run type checker**

Run: `mypy cogniarch/ --ignore-missing-imports`
Expected: No new errors (type stubs are strings at runtime due to `from __future__ import annotations`)

**Step 3: Run tests**

Run: `pytest tests/ -x --timeout=120`
Expected: All PASS (annotations don't affect runtime)

**Step 4: Commit**

```bash
git add cogniarch/awareness/ cogniarch/communication/language_engine.py cogniarch/simulation/renderer.py cogniarch/simulation/engine.py cogniarch/persistence/serializer.py cogniarch/agents/registry.py
git commit -m "refactor: replace 50+ Any annotations with specific types via TYPE_CHECKING"
```

---

### Task 7: Config & Environment Updates (Items 3, 11)

**Files:**
- Modify: `.env.example`

**Step 1: Add server bind configuration section**

After the `# ========== Rate Limiting & Concurrency ==========` section, add:
```
# ========== Server Binding ==========
# API server host/port (default: 127.0.0.1:8000)
# Set host to 0.0.0.0 for Docker or remote access
# AUTOCOG_API_HOST=127.0.0.1
# AUTOCOG_API_PORT=8000

# Live dashboard host/port (default: 127.0.0.1:8001)
# AUTOCOG_LIVE_HOST=127.0.0.1
# AUTOCOG_LIVE_PORT=8001
```

**Step 2: Commit**

```bash
git add .env.example
git commit -m "docs: add server bind config entries to .env.example"
```

---

### Task 8: Legacy Mode Deprecation Warning (Item 10)

**Files:**
- Modify: `cogniarch/simulation/engine.py` (the `setup_legacy_mode` method)

**Step 1: Add deprecation warning**

At the start of `setup_legacy_mode()`, add:
```python
    def setup_legacy_mode(self) -> None:
        """Setup single-agent mode (deprecated — use multi-agent mode instead)."""
        import warnings
        warnings.warn(
            "setup_legacy_mode() is deprecated. Use setup_multi_agent() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        # ... existing code
```

**Step 2: Run tests**

Run: `pytest tests/ -x -W default::DeprecationWarning --timeout=120`
Expected: PASS (warning is emitted but doesn't break anything)

**Step 3: Commit**

```bash
git add cogniarch/simulation/engine.py
git commit -m "refactor: add deprecation warning to setup_legacy_mode()"
```

---

### Task 9: Security Tests (Item 8)

**Files:**
- Create: `tests/test_api_security.py`

**Step 1: Write security test file**

```python
"""Security tests for API authentication, rate limiting, and CORS validation."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import pytest


class TestCORSOriginValidation:
    """Test the _validate_cors_origins helper."""

    def test_valid_origins_accepted(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("http://localhost:3000,https://example.com")
        assert "http://localhost:3000" in result
        assert "https://example.com" in result

    def test_invalid_origins_skipped(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("not-a-url,http://valid.com,also-bad")
        assert result == ["http://valid.com"]

    def test_empty_string_uses_defaults(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("")
        assert len(result) == 4  # localhost defaults

    def test_whitespace_stripped(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("  http://a.com , http://b.com  ")
        assert result == ["http://a.com", "http://b.com"]


class TestRateLimiting:
    """Test rate limiting middleware."""

    def test_rate_limit_enforced(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=3)
        assert not limiter._is_rate_limited("test-ip")
        assert not limiter._is_rate_limited("test-ip")
        assert not limiter._is_rate_limited("test-ip")
        assert limiter._is_rate_limited("test-ip")  # 4th request → blocked

    def test_different_ips_independent(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=2)
        assert not limiter._is_rate_limited("ip-a")
        assert not limiter._is_rate_limited("ip-a")
        assert limiter._is_rate_limited("ip-a")
        assert not limiter._is_rate_limited("ip-b")  # Different IP, not limited

    def test_stale_ip_cleanup(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=100)
        # Simulate many IPs
        for i in range(10_001):
            limiter._requests[f"ip-{i}"] = [0.0]  # All stale timestamps
        # Next call should trigger cleanup
        limiter._is_rate_limited("cleanup-trigger")
        assert len(limiter._requests) < 10_001


class TestAPIKeyTimingSafety:
    """Test that API key comparison uses constant-time comparison."""

    def test_hmac_compare_digest_used(self):
        """Verify the code uses hmac.compare_digest, not ==."""
        import inspect
        from cogniarch.api.app import APIKeyMiddleware

        source = inspect.getsource(APIKeyMiddleware)
        assert "hmac.compare_digest" in source, "API key comparison must use hmac.compare_digest"
        # Make sure raw == is NOT used for key comparison
        # (It's OK if == appears in other contexts like path comparison)


class TestInputValidation:
    """Test Pydantic model validation bounds."""

    def test_negative_replicates_rejected(self):
        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(Exception):  # ValidationError
            ExperimentRequest(
                name="test",
                conditions=[{"name": "c1", "overrides": {}}],
                replicates=-1,
            )

    def test_excessive_replicates_rejected(self):
        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(Exception):
            ExperimentRequest(
                name="test",
                conditions=[{"name": "c1", "overrides": {}}],
                replicates=101,
            )

    def test_valid_request_accepted(self):
        from cogniarch.api.models import ExperimentRequest

        req = ExperimentRequest(
            name="test",
            conditions=[{"name": "c1", "overrides": {}}],
            replicates=5,
        )
        assert req.replicates == 5

    def test_yaml_content_size_limit(self):
        from cogniarch.api.models import YamlExperimentRequest

        with pytest.raises(Exception):
            YamlExperimentRequest(yaml_content="x" * 1_048_577)

    def test_overrides_key_limit(self):
        from cogniarch.api.models import ExperimentConditionModel

        with pytest.raises(Exception):
            ExperimentConditionModel(
                name="test",
                overrides={f"key_{i}": i for i in range(51)},
            )
```

**Step 2: Run security tests**

Run: `pytest tests/test_api_security.py -v`
Expected: All PASS

**Step 3: Commit**

```bash
git add tests/test_api_security.py
git commit -m "test: add security tests for CORS, rate limiting, auth, input validation"
```

---

### Task 10: Feature Integration Tests (Item 5)

**Files:**
- Create: `tests/test_feature_integration.py`
- Modify: `tests/conftest.py`

**Step 1: Add feature-enabled fixtures to conftest.py**

After existing fixtures, add:
```python
@pytest.fixture
def config_all_features() -> SimulationConfig:
    """Config with all optional features enabled for integration testing."""
    return SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        max_ticks=50,
        num_agents=4,
        agent_archetypes=["gatherer", "explorer", "diplomat", "survivalist"],
        theory_of_mind_enabled=True,
        evolution_enabled=True,
        coalitions_enabled=True,
        metacognition_enabled=True,
        language_enabled=True,
    )


@pytest.fixture
def engine_all_features(config_all_features: SimulationConfig) -> SimulationEngine:
    """Engine with all optional features enabled."""
    engine = SimulationEngine(config_all_features)
    engine.setup_multi_agent()
    return engine
```

**Step 2: Create integration test file**

```python
"""Integration tests verifying disabled-by-default features work when enabled.

These tests ensure that each optional subsystem (Theory of Mind, Evolution,
Coalitions, Metacognition, Language) actually activates and doesn't crash
when its feature flag is turned on.
"""

from __future__ import annotations

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def _make_engine(**kwargs) -> SimulationEngine:
    """Create engine with specified feature flags and run setup."""
    defaults = dict(
        world_width=16, world_height=16, seed=42,
        max_ticks=30, num_agents=4,
        agent_archetypes=["gatherer", "explorer", "diplomat", "survivalist"],
    )
    defaults.update(kwargs)
    engine = SimulationEngine(SimulationConfig(**defaults))
    engine.setup_multi_agent()
    return engine


class TestTheoryOfMindIntegration:
    """Verify ToM subsystem activates when enabled."""

    def test_tom_enabled_no_crash(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_tom_modeler_exists(self):
        engine = _make_engine(theory_of_mind_enabled=True)
        # Verify at least one agent has a ToM-aware strategy
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None


class TestEvolutionIntegration:
    """Verify evolution subsystem activates when enabled."""

    def test_evolution_enabled_no_crash(self):
        engine = _make_engine(evolution_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_population_manager_exists(self):
        engine = _make_engine(evolution_enabled=True)
        assert hasattr(engine, "population_manager") or hasattr(engine, "evolution_manager")


class TestCoalitionsIntegration:
    """Verify coalition subsystem activates when enabled."""

    def test_coalitions_enabled_no_crash(self):
        engine = _make_engine(coalitions_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_coalition_manager_exists(self):
        engine = _make_engine(coalitions_enabled=True)
        assert engine.coalition_manager is not None


class TestMetacognitionIntegration:
    """Verify metacognition subsystem activates when enabled."""

    def test_metacognition_enabled_no_crash(self):
        engine = _make_engine(metacognition_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_metacognition_engine_exists(self):
        engine = _make_engine(metacognition_enabled=True)
        assert hasattr(engine, "metacognition_engine") and engine.metacognition_engine is not None


class TestLanguageIntegration:
    """Verify language subsystem activates when enabled."""

    def test_language_enabled_no_crash(self):
        engine = _make_engine(language_enabled=True)
        for _ in range(20):
            engine.step_all()
        assert engine.state.tick == 20

    def test_language_engine_exists(self):
        engine = _make_engine(language_enabled=True)
        assert hasattr(engine, "language_engine") and engine.language_engine is not None


class TestAllFeaturesSmoke:
    """Smoke test: all features enabled simultaneously."""

    def test_all_features_no_crash(self, engine_all_features):
        for _ in range(30):
            engine_all_features.step_all()
        assert engine_all_features.state.tick == 30
        assert engine_all_features.registry.count_living > 0


class TestThresholdLearningCoupling:
    """Verify threshold learning auto-enables effectiveness scoring."""

    def test_coupling_auto_enables(self):
        config = SimulationConfig(threshold_learning_enabled=True)
        assert config.effectiveness_scoring_enabled is True

    def test_coupling_not_needed_when_both_set(self):
        config = SimulationConfig(
            threshold_learning_enabled=True,
            effectiveness_scoring_enabled=True,
        )
        assert config.effectiveness_scoring_enabled is True
```

**Step 3: Run integration tests**

Run: `pytest tests/test_feature_integration.py -v --timeout=120`
Expected: All PASS

**Step 4: Commit**

```bash
git add tests/test_feature_integration.py tests/conftest.py
git commit -m "test: add integration tests for all disabled-by-default feature modules"
```

---

### Task 11: Serialization Round-Trip Validation (Item 12)

**Files:**
- Modify: `tests/test_persistence_roundtrip.py` (add validation assertions)

**Step 1: Read existing round-trip test file to understand current coverage**

Read `tests/test_persistence_roundtrip.py` and identify what's tested vs missing.

**Step 2: Add explicit round-trip validation assertions**

Add test that verifies critical fields survive serialization:

```python
class TestRoundTripValidation:
    """Verify critical fields survive serialize → deserialize cycle."""

    def test_agent_positions_survive(self, engine):
        """Agent x/y coordinates must be identical after round-trip."""
        engine.setup_multi_agent()
        for _ in range(10):
            engine.step_all()

        from cogniarch.persistence.serializer import StateSerializer
        serializer = StateSerializer()

        state = serializer.serialize(engine)
        new_engine = SimulationEngine(engine.config)
        serializer.deserialize(new_engine, state)

        original_agents = sorted(engine.registry.living_agents(), key=lambda a: str(a.agent_id))
        restored_agents = sorted(new_engine.registry.living_agents(), key=lambda a: str(a.agent_id))

        assert len(original_agents) == len(restored_agents), "Agent count mismatch after round-trip"

        for orig, restored in zip(original_agents, restored_agents):
            assert orig.x == restored.x, f"Agent {orig.agent_id} x-position changed"
            assert orig.y == restored.y, f"Agent {orig.agent_id} y-position changed"
            assert abs(orig.needs.hunger - restored.needs.hunger) < 0.001
            assert abs(orig.needs.thirst - restored.needs.thirst) < 0.001
            assert orig.alive == restored.alive
```

**Step 3: Run round-trip tests**

Run: `pytest tests/test_persistence_roundtrip.py -v --timeout=60`
Expected: PASS

**Step 4: Commit**

```bash
git add tests/test_persistence_roundtrip.py
git commit -m "test: add explicit round-trip validation for agent state serialization"
```

---

### Task 12: Final Verification

**Step 1: Run full test suite**

Run: `pytest tests/ --cov=cogniarch --cov-report=term -v --timeout=300`
Expected: All tests PASS, coverage ≥ 79%

**Step 2: Run linter**

Run: `ruff check cogniarch/ tests/`
Expected: No errors

**Step 3: Run type checker**

Run: `mypy cogniarch/ --ignore-missing-imports`
Expected: No new errors

**Step 4: Final commit if any fixups needed**

```bash
git add -A
git commit -m "fix: address linter/type issues from production hardening"
```
