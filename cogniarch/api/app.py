"""FastAPI application for experiment runner HTTP access."""

from __future__ import annotations

import hmac
import logging
import os
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import yaml  # type: ignore[import-untyped]
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from cogniarch.experiments.analysis import ResultAnalyzer
from cogniarch.experiments.config import ExperimentConfig
from cogniarch.experiments.registry import ExperimentRegistry
from cogniarch.experiments.runner import RunResult
from cogniarch.logging_config import setup_logging

from .llm_endpoint import router as llm_router
from .models import (
    AnalysisRequest,
    AnalysisResponse,
    ConditionSummaryModel,
    ExperimentListResponse,
    ExperimentRequest,
    ExperimentResponse,
    ExperimentStatusResponse,
    HealthResponse,
    MetricStatsModel,
    PairwiseComparisonModel,
    ProvenanceModel,
    RegistryEntryModel,
    RunResultModel,
    YamlExperimentRequest,
)
from .runner_service import RunnerService, build_experiment_config_from_request

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)


# Environment configuration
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

_API_KEY = os.environ.get("AUTOCOG_API_KEY", "")

if not _API_KEY:
    logger.warning(
        "AUTOCOG_API_KEY is not set — API is running in dev mode with NO authentication. "
        "Set AUTOCOG_API_KEY to enable auth before exposing to untrusted networks."
    )

# Global service instance
runner_service = RunnerService()
analyzer = ResultAnalyzer()
registry = ExperimentRegistry()

# Create FastAPI app
app = FastAPI(
    title="CogniArch Experiment API",
    description="HTTP API for running cognitive architecture experiments",
    version="0.2.0",
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Key Authentication Middleware
class APIKeyMiddleware(BaseHTTPMiddleware):
    """Middleware to enforce API key authentication if AUTOCOG_API_KEY is set.

    When no API key is configured, all requests are allowed (dev mode)
    with a warning logged at startup.
    """

    EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    _dev_mode_warned = False

    async def dispatch(self, request: Request, call_next):
        # Skip auth if no API key configured (dev mode)
        if not _API_KEY:
            return await call_next(request)

        # Skip auth for exempt paths
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        # Check Authorization: Bearer <key>
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            provided_key = auth_header[7:]  # Remove "Bearer " prefix
            if hmac.compare_digest(provided_key, _API_KEY):
                return await call_next(request)

        # Check X-API-Key: <key>
        api_key_header = request.headers.get("X-API-Key", "")
        if hmac.compare_digest(api_key_header, _API_KEY):
            return await call_next(request)

        # Auth failed
        return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})


app.add_middleware(APIKeyMiddleware)


# ========== Rate Limiting ==========

# Environment-configurable limits
_RATE_LIMIT_RPM = int(os.environ.get("AUTOCOG_RATE_LIMIT_RPM", "60"))  # requests/min
_MAX_CONCURRENT_EXPERIMENTS = int(os.environ.get("AUTOCOG_MAX_CONCURRENT_EXPERIMENTS", "3"))

# Trusted proxy IPs that may set X-Forwarded-For (e.g. nginx, load balancers)
_TRUSTED_PROXIES: frozenset[str] = frozenset(
    ip.strip()
    for ip in os.environ.get("AUTOCOG_TRUSTED_PROXIES", "127.0.0.1,::1").split(",")
    if ip.strip()
)

_MAX_CONCURRENT_SIMULATIONS = int(os.environ.get("AUTOCOG_MAX_CONCURRENT_SIMULATIONS", "5"))

# Global concurrency counter for long-running endpoints
_experiment_semaphore = threading.Semaphore(_MAX_CONCURRENT_EXPERIMENTS)
_simulate_semaphore = threading.Semaphore(_MAX_CONCURRENT_SIMULATIONS)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter per client IP.

    Limits total requests per minute. Long-running endpoints
    (/experiments/run, /llm/benchmark) are additionally guarded by a
    concurrency semaphore.
    """

    EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    def __init__(self, app, requests_per_minute: int = _RATE_LIMIT_RPM):
        super().__init__(app)
        self._rpm = requests_per_minute
        self._lock = threading.Lock()
        self._requests: dict[str, list[float]] = defaultdict(list)

    def _client_ip(self, request: Request) -> str:
        direct_ip = request.client.host if request.client else "unknown"
        if direct_ip in _TRUSTED_PROXIES:
            forwarded = request.headers.get("X-Forwarded-For")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return direct_ip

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
                    ip for ip, ts in self._requests.items() if not ts or ts[-1] <= window_start
                ]
                for ip in stale_ips:
                    del self._requests[ip]

            if len(self._requests[client_ip]) >= self._rpm:
                return True
            self._requests[client_ip].append(now)
            return False

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        client_ip = self._client_ip(request)

        if self._is_rate_limited(client_ip):
            logger.warning("Rate limit exceeded for %s on %s", client_ip, request.url.path)
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again later."},
                headers={"Retry-After": "60"},
            )

        return await call_next(request)


app.add_middleware(RateLimitMiddleware)

# Include LLM testing router
app.include_router(llm_router, prefix="/llm", tags=["LLM"])


# ========== Health Check ==========


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="0.2.0")


# ========== Experiment Execution ==========


@app.post("/experiments/run", response_model=ExperimentResponse, tags=["Experiments"])
async def run_experiment(request: ExperimentRequest):
    """Run experiment synchronously (blocks until complete).

    For long-running experiments, use /experiments/run-async instead.
    Subject to concurrency limit (default: 3 concurrent experiments).
    """
    if not _experiment_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail=(
                f"Too many concurrent experiments (limit: {_MAX_CONCURRENT_EXPERIMENTS}). "
                "Use /experiments/run-async or wait for a slot."
            ),
        )

    try:
        # Build experiment config
        config = build_experiment_config_from_request(request.model_dump())
        logger.info(f"Starting experiment: {request.name}")

        # Run synchronously
        job = runner_service.run_experiment_sync(config)

        # Convert to response
        if job.status == "failed":
            logger.error(f"Experiment {job.experiment_id} failed: {job.error}")
            return ExperimentResponse(  # type: ignore[call-arg]
                experiment_id=job.experiment_id,
                status="failed",
                results=[],
                summaries=[],
                error=job.error,
            )

        # Convert results
        results = [
            RunResultModel(
                condition_name=r.condition_name,
                replicate=r.replicate,
                seed=r.seed,
                metrics=r.metrics,
                duration_seconds=r.duration_seconds,
                trajectory_path=r.trajectory_path,
            )
            for r in (job.results or [])
        ]

        # Convert summaries
        summaries = [
            ConditionSummaryModel(
                condition_name=s.condition_name,
                n=s.n,
                metrics={
                    metric_name: MetricStatsModel(**stats)
                    for metric_name, stats in s.metrics.items()
                },
            )
            for s in (job.summaries or [])
        ]

        # Convert comparisons
        comparisons = [
            PairwiseComparisonModel(
                condition_a=c["condition_a"],
                condition_b=c["condition_b"],
                metric=c["metric"],
                mean_diff=c["mean_diff"],
                effect_size=c["effect_size"],
            )
            for c in (job.comparisons or [])
        ]

        # Convert provenance
        provenance = None
        if job.provenance:
            provenance = ProvenanceModel(**job.provenance.to_dict())

        logger.info(f"Experiment {job.experiment_id} completed successfully")
        return ExperimentResponse(  # type: ignore[call-arg]
            experiment_id=job.experiment_id,
            status="completed",
            results=results,
            summaries=summaries,
            comparisons=comparisons,
            provenance=provenance,
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Experiment failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        _experiment_semaphore.release()


@app.post("/experiments/run-async", response_model=ExperimentStatusResponse, tags=["Experiments"])
async def run_experiment_async(request: ExperimentRequest):
    """Submit experiment to run in background.

    Returns immediately with experiment_id.
    Use GET /experiments/{experiment_id}/status to check progress.
    """
    try:
        # Build experiment config
        config = build_experiment_config_from_request(request.model_dump())

        # Submit to background
        experiment_id = runner_service.submit_experiment(config)
        logger.info(f"Submitted experiment to background: {experiment_id}")

        return ExperimentStatusResponse(  # type: ignore[call-arg]
            experiment_id=experiment_id,
            status="running",
            progress={"total_runs": 0, "completed_runs": 0},
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Failed to submit experiment: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e


@app.post("/experiments/run-yaml", response_model=ExperimentResponse, tags=["Experiments"])
async def run_experiment_from_yaml(request: YamlExperimentRequest):
    """Run experiment from YAML configuration text.

    Accepts YAML as text body, validates structure, parses it,
    and runs synchronously.
    """
    # Pre-validate: parse YAML in-memory before touching disk
    try:
        parsed = yaml.safe_load(request.yaml_content)
    except yaml.YAMLError as e:
        logger.warning("Invalid YAML submitted to /experiments/run-yaml: %s", e)
        raise HTTPException(
            status_code=422,
            detail=f"Invalid YAML syntax: {str(e)[:300]}",
        ) from e

    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=422,
            detail=f"YAML must be a mapping, got {type(parsed).__name__}",
        )

    required_keys = {"name", "conditions"}
    missing = required_keys - set(parsed.keys())
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"YAML missing required keys: {', '.join(sorted(missing))}",
        )

    try:
        # Write YAML to temporary file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(request.yaml_content)
            yaml_path = f.name

        try:
            # Load config from YAML
            config = ExperimentConfig.from_yaml(yaml_path)

            # Run synchronously
            job = runner_service.run_experiment_sync(config, config_yaml_path=yaml_path)

            # Convert to response (same as run_experiment)
            if job.status == "failed":
                return ExperimentResponse(  # type: ignore[call-arg]
                    experiment_id=job.experiment_id,
                    status="failed",
                    results=[],
                    summaries=[],
                    error=job.error,
                )

            results = [
                RunResultModel(
                    condition_name=r.condition_name,
                    replicate=r.replicate,
                    seed=r.seed,
                    metrics=r.metrics,
                    duration_seconds=r.duration_seconds,
                    trajectory_path=r.trajectory_path,
                )
                for r in (job.results or [])
            ]

            summaries = [
                ConditionSummaryModel(
                    condition_name=s.condition_name,
                    n=s.n,
                    metrics={
                        metric_name: MetricStatsModel(**stats)
                        for metric_name, stats in s.metrics.items()
                    },
                )
                for s in (job.summaries or [])
            ]

            comparisons = [
                PairwiseComparisonModel(
                    condition_a=c["condition_a"],
                    condition_b=c["condition_b"],
                    metric=c["metric"],
                    mean_diff=c["mean_diff"],
                    effect_size=c["effect_size"],
                )
                for c in (job.comparisons or [])
            ]

            provenance = None
            if job.provenance:
                provenance = ProvenanceModel(**job.provenance.to_dict())

            return ExperimentResponse(  # type: ignore[call-arg]
                experiment_id=job.experiment_id,
                status="completed",
                results=results,
                summaries=summaries,
                comparisons=comparisons,
                provenance=provenance,
            )

        finally:
            # Clean up temp file
            Path(yaml_path).unlink(missing_ok=True)

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("YAML experiment failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e


# ========== Experiment Status & Results ==========


@app.get(
    "/experiments/{experiment_id}/status",
    response_model=ExperimentStatusResponse,
    tags=["Experiments"],
)
async def get_experiment_status(experiment_id: str):
    """Get experiment status and progress."""
    job = runner_service.get_status(experiment_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    return ExperimentStatusResponse(
        experiment_id=job.experiment_id,
        status=job.status,
        progress=job.progress,
        error=job.error,
    )


@app.get(
    "/experiments/{experiment_id}/results",
    response_model=ExperimentResponse,
    tags=["Experiments"],
)
async def get_experiment_results(experiment_id: str):
    """Get full experiment results (only available when completed)."""
    job = runner_service.get_status(experiment_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    if job.status == "running":
        return JSONResponse(
            status_code=425,
            content={"detail": "Experiment still running. Poll again after Retry-After seconds."},
            headers={"Retry-After": "5"},
        )

    if job.status == "failed":
        return ExperimentResponse(  # type: ignore[call-arg]
            experiment_id=job.experiment_id,
            status="failed",
            results=[],
            summaries=[],
            error=job.error,
        )

    # Convert results
    results = [
        RunResultModel(
            condition_name=r.condition_name,
            replicate=r.replicate,
            seed=r.seed,
            metrics=r.metrics,
            duration_seconds=r.duration_seconds,
            trajectory_path=r.trajectory_path,
        )
        for r in (job.results or [])
    ]

    summaries = [
        ConditionSummaryModel(
            condition_name=s.condition_name,
            n=s.n,
            metrics={
                metric_name: MetricStatsModel(**stats) for metric_name, stats in s.metrics.items()
            },
        )
        for s in (job.summaries or [])
    ]

    comparisons = [
        PairwiseComparisonModel(
            condition_a=c["condition_a"],
            condition_b=c["condition_b"],
            metric=c["metric"],
            mean_diff=c["mean_diff"],
            effect_size=c["effect_size"],
        )
        for c in (job.comparisons or [])
    ]

    provenance = None
    if job.provenance:
        provenance = ProvenanceModel(**job.provenance.to_dict())

    return ExperimentResponse(  # type: ignore[call-arg]
        experiment_id=job.experiment_id,
        status="completed",
        results=results,
        summaries=summaries,
        comparisons=comparisons,
        provenance=provenance,
    )


# ========== Registry ==========


@app.get("/experiments", response_model=ExperimentListResponse, tags=["Registry"])
async def list_experiments():
    """List all experiments from registry."""
    try:
        experiments = registry.list_experiments()

        entries = [
            RegistryEntryModel(
                provenance=ProvenanceModel(**exp["provenance"]),
                results_dir=exp["results_dir"],
            )
            for exp in experiments
        ]

        return ExperimentListResponse(experiments=entries)

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Failed to list experiments: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e


@app.get("/experiments/{experiment_id}", response_model=RegistryEntryModel, tags=["Registry"])
async def get_experiment_from_registry(experiment_id: str):
    """Get experiment details from registry by ID."""
    try:
        experiments = registry.list_experiments(
            filter_by={"provenance.experiment_id": experiment_id}
        )

        if not experiments:
            raise HTTPException(
                status_code=404,
                detail=f"Experiment {experiment_id} not found in registry",
            )

        exp = experiments[0]
        return RegistryEntryModel(
            provenance=ProvenanceModel(**exp["provenance"]),
            results_dir=exp["results_dir"],
        )

    except HTTPException:
        raise
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Failed to get experiment from registry: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e


# ========== Analysis ==========


@app.post("/experiments/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_results(request: AnalysisRequest):
    """Analyze a list of run results.

    Accepts run results and returns summaries and pairwise comparisons.
    """
    try:
        # Convert request models to RunResult dataclass instances
        results = [
            RunResult(
                condition_name=r.condition_name,
                replicate=r.replicate,
                seed=r.seed,
                metrics=r.metrics,
                duration_seconds=r.duration_seconds,
                trajectory_path=r.trajectory_path,
            )
            for r in request.results
        ]

        # Analyze
        summaries = analyzer.summarize(results)
        comparisons = analyzer.pairwise_comparison(results)

        # Convert to response models
        summary_models = [
            ConditionSummaryModel(
                condition_name=s.condition_name,
                n=s.n,
                metrics={
                    metric_name: MetricStatsModel(**stats)
                    for metric_name, stats in s.metrics.items()
                },
            )
            for s in summaries
        ]

        comparison_models = [
            PairwiseComparisonModel(
                condition_a=c["condition_a"],
                condition_b=c["condition_b"],
                metric=c["metric"],
                mean_diff=c["mean_diff"],
                effect_size=c["effect_size"],
            )
            for c in comparisons
        ]

        return AnalysisResponse(
            summaries=summary_models,
            comparisons=comparison_models,
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error") from e


# --- Ad-hoc simulation endpoint ---

from pydantic import BaseModel as _BaseModel  # noqa: E402
from pydantic import Field as _Field  # noqa: E402


class SimulateRequest(_BaseModel):
    """Request model for ad-hoc simulation runs."""

    num_agents: int = _Field(default=5, ge=1, le=100)
    max_ticks: int = _Field(default=100, ge=1, le=10_000)
    seed: int = _Field(default=42, ge=0)
    world_width: int = _Field(default=32, ge=4, le=512)
    world_height: int = _Field(default=32, ge=4, le=512)
    default_architecture: str = "reactive"


class SimulateResponse(_BaseModel):
    """Response model for simulation results."""

    ticks_completed: int
    agents_alive: int
    agents_dead: int
    seed: int
    metrics: dict


@app.post("/simulate", response_model=SimulateResponse)
async def simulate(request: SimulateRequest):
    """Run an ad-hoc simulation and return summary results.

    Accepts basic simulation parameters and returns metrics when complete.
    For batch experiments, use /experiments/run instead.
    """
    import asyncio

    from cogniarch.config import SimulationConfig
    from cogniarch.simulation.engine import SimulationEngine

    if not _simulate_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent simulations. Try again later.",
        )

    def _run_sim_sync():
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

        # Build metrics summary from latest tick
        latest = engine.metrics_collector.latest()
        metrics = {}
        if latest:
            metrics = {
                "total_ticks": engine.metrics_collector.total_ticks,
                "cooperation_events": latest.cooperation_events,
                "aggression_events": latest.aggression_events,
                "avg_health": round(latest.avg_health, 1),
                "avg_hunger": round(latest.avg_hunger, 1),
                "avg_thirst": round(latest.avg_thirst, 1),
                "avg_energy": round(latest.avg_energy, 1),
            }

        return SimulateResponse(
            ticks_completed=engine.state.tick,
            agents_alive=engine.registry.count_living,
            agents_dead=engine.registry.count_dead,
            seed=config.seed,
            metrics=metrics,
        )

    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_sim_sync)

    except Exception as e:
        logger.error("Simulation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Simulation failed") from e
    finally:
        _simulate_semaphore.release()
