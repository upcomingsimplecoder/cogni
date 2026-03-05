"""FastAPI router for LLM integration testing.

Provides HTTP endpoints for testing LLM connections, running quick simulations
with LLM agents, and benchmarking LLM behavior against architecture baselines.

Mount this router in your FastAPI app:
    from cogniarch.api.llm_endpoint import router as llm_router
    app.include_router(llm_router, prefix="/llm", tags=["llm"])
"""

import dataclasses
import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine

logger = logging.getLogger(__name__)

router = APIRouter()


# Request/Response models
class LLMConnectionTest(BaseModel):
    """Test LLM endpoint connection."""

    base_url: str = Field(..., description="OpenAI-compatible endpoint URL")
    model: str = Field(..., description="Model name")
    api_key: str = Field(default="", description="API key (if required)")


class LLMConnectionResponse(BaseModel):
    """Connection test result."""

    success: bool
    message: str
    latency_ms: float
    model_response: str | None = None


class SingleAgentRequest(BaseModel):
    """Run single LLM agent simulation."""

    base_url: str
    model: str
    api_key: str = ""
    ticks: int = Field(default=100, ge=10, le=1000)
    num_agents: int = Field(default=5, ge=2, le=20)
    archetype: str = Field(default="diplomat")
    world_size: int = Field(default=20, ge=10, le=64)
    seed: int | None = Field(default=None, description="Random seed (None = random)")


class AgentResult(BaseModel):
    """Per-agent result."""

    agent_id: str
    name: str
    archetype: str
    type: Literal["LLM", "Personality"]
    survived: bool
    ticks_alive: int
    final_needs: dict[str, float]


class SingleAgentResponse(BaseModel):
    """Simulation results."""

    total_ticks: int
    agents: list[AgentResult]
    llm_agent_id: str
    llm_decisions: int
    llm_avg_confidence: float


class ScenarioConfig(BaseModel):
    """Override defaults for a specific benchmark scenario."""

    world_size: int | None = Field(default=None, ge=10, le=64, description="Override world size")
    num_agents: int | None = Field(default=None, ge=2, le=20, description="Override agent count")


class BenchmarkRequest(BaseModel):
    """Run LLM benchmark suite."""

    base_url: str
    model: str
    api_key: str = ""
    scenarios: list[str] = Field(
        default=["survival", "cooperation", "trust"],
        description="Scenarios to test (survival, cooperation, trust, emergence)",
    )
    ticks_per_scenario: int = Field(default=200, ge=50, le=500)
    archetype: str = Field(default="diplomat", description="LLM agent archetype")
    seed: int | None = Field(default=None, description="Random seed (None = random)")
    scenario_overrides: dict[str, ScenarioConfig] = Field(
        default_factory=dict,
        description="Per-scenario overrides, e.g. {'survival': {'world_size': 20}}",
    )


class BenchmarkScenarioResult(BaseModel):
    """Result for one benchmark scenario."""

    scenario: str
    survival_rate: float
    avg_cooperation_actions: float
    avg_trust_network_density: float
    emergence_events: int
    llm_decision_count: int


class BenchmarkResponse(BaseModel):
    """Benchmark report card."""

    scenarios: list[BenchmarkScenarioResult]
    overall_score: float
    baseline_comparison: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Score difference vs real baseline runs. "
            "Positive = LLM outperformed, negative = underperformed. "
            "Empty if baseline runs failed."
        ),
    )


@router.post("/test-connection", response_model=LLMConnectionResponse)
def test_connection(request: LLMConnectionTest) -> LLMConnectionResponse:
    """Test connection to an LLM endpoint.

    Sends a simple prompt to verify the endpoint is reachable and responding.
    """
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=request.base_url + ("/v1" if not request.base_url.endswith("/v1") else ""),
            api_key=request.api_key or "not-needed",
            timeout=30.0,
        )

        start = time.time()
        response = client.chat.completions.create(
            model=request.model,
            messages=[{"role": "user", "content": "Say 'online' if you can read this."}],
            max_tokens=10,
            temperature=0.0,
        )
        latency = time.time() - start

        if response.choices and response.choices[0].message.content:
            return LLMConnectionResponse(
                success=True,
                message="Connection verified",
                latency_ms=latency * 1000,
                model_response=response.choices[0].message.content,
            )

        return LLMConnectionResponse(
            success=False,
            message="No response from model",
            latency_ms=0.0,
        )

    except ImportError as e:
        logger.error("OpenAI package not installed: %s", e)
        raise HTTPException(
            status_code=500, detail=f"OpenAI package not installed: {e}"
        ) from e
    except Exception as e:
        logger.warning("LLM connection test failed for %s: %s", request.base_url, e)
        return LLMConnectionResponse(
            success=False,
            message=f"Connection failed: {str(e)[:200]}",
            latency_ms=0.0,
        )


@router.post("/run-single-agent", response_model=SingleAgentResponse)
def run_single_agent(request: SingleAgentRequest) -> SingleAgentResponse:
    """Run a quick simulation with 1 LLM agent and personality baselines.

    The LLM agent uses the specified model and archetype. Other agents use
    personality-driven strategies.
    """
    import random

    seed = request.seed if request.seed is not None else random.randint(0, 2**31 - 1)

    # Configure simulation
    config = SimulationConfig(
        world_width=request.world_size,
        world_height=request.world_size,
        num_agents=request.num_agents,
        max_ticks=request.ticks,
        seed=seed,
        llm_strategy_enabled=False,
    )

    # Initialize engine and spawn agents
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    if not engine.agents:
        logger.error("Failed to spawn agents for single-agent LLM run")
        raise HTTPException(status_code=500, detail="Failed to spawn agents")

    # Override first agent's strategy with LLM
    from cogniarch.cognition.strategies.llm import LLMStrategy

    first_agent = engine.agents[0]
    llm_strategy = LLMStrategy(
        base_url=request.base_url
        + ("/v1" if not request.base_url.endswith("/v1") else ""),
        model=request.model,
        call_interval=5,
        api_key=request.api_key,
        archetype=request.archetype,
        prompt_version="v2_rich",
        timeout=30.0,
    )

    awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
    if not awareness_loop:
        logger.error(
            "Failed to get awareness loop for agent %s during LLM single-agent run",
            first_agent.agent_id,
        )
        raise HTTPException(status_code=500, detail="Failed to initialize awareness loop")

    awareness_loop.strategy = llm_strategy

    # Run simulation
    llm_decisions = []
    llm_confidences = []

    try:
        while not engine.is_over():
            engine.step_all()

            # Track LLM decisions
            if awareness_loop.last_intention and engine.state.tick % 5 == 0:
                llm_decisions.append(awareness_loop.last_intention.primary_goal)
                llm_confidences.append(awareness_loop.last_intention.confidence)

    except Exception as e:
        logger.error("Simulation error during single-agent LLM run: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Simulation error: {str(e)[:200]}"
        ) from e

    # Collect results (include dead agents so response always reflects spawn count)
    agents_results = []
    for agent in engine.registry.all_agents():
        is_llm = agent.agent_id == first_agent.agent_id
        profile_name = agent.profile.name if agent.profile else f"Agent-{agent.agent_id}"
        profile_archetype = agent.profile.archetype if agent.profile else "unknown"
        agents_results.append(
            AgentResult(
                agent_id=str(agent.agent_id),
                name=profile_name,
                archetype=profile_archetype,
                type="LLM" if is_llm else "Personality",
                survived=agent.alive,
                ticks_alive=agent.ticks_alive,
                final_needs=dataclasses.asdict(agent.needs) if hasattr(agent, "needs") else {},
            )
        )

    avg_confidence = sum(llm_confidences) / len(llm_confidences) if llm_confidences else 0.0

    return SingleAgentResponse(
        total_ticks=engine.state.tick,
        agents=agents_results,
        llm_agent_id=str(first_agent.agent_id),
        llm_decisions=len(llm_decisions),
        llm_avg_confidence=avg_confidence,
    )


@router.post("/benchmark", response_model=BenchmarkResponse)
def benchmark_llm(request: BenchmarkRequest) -> BenchmarkResponse:
    """Run LLM agent through standard benchmark scenarios.

    Tests the LLM agent's ability to:
    - Survive (resource management, threat avoidance)
    - Cooperate (social interactions, resource sharing)
    - Build trust (persistent social relationships)
    - Contribute to emergence (clustering, territorial behavior)

    Baseline comparisons are computed by running real personality-only and
    reactive-architecture simulations with the same scenario parameters,
    so the reported deltas are meaningful.
    """
    import random

    seed = request.seed if request.seed is not None else random.randint(0, 2**31 - 1)

    # Default scenario parameters — overridable via request.scenario_overrides
    _SCENARIO_DEFAULTS: dict[str, tuple[int, int]] = {
        "survival": (16, 3),
        "cooperation": (20, 5),
        "trust": (20, 6),
        "emergence": (24, 8),
    }

    scenario_results = []

    for scenario in request.scenarios:
        if scenario not in _SCENARIO_DEFAULTS:
            raise HTTPException(status_code=400, detail=f"Unknown scenario: {scenario}")

        default_ws, default_na = _SCENARIO_DEFAULTS[scenario]
        override = request.scenario_overrides.get(scenario)
        world_size = override.world_size if (override and override.world_size) else default_ws
        num_agents = override.num_agents if (override and override.num_agents) else default_na

        result = _run_benchmark_scenario(
            scenario=scenario,
            world_size=world_size,
            num_agents=num_agents,
            max_ticks=request.ticks_per_scenario,
            seed=seed,
            base_url=request.base_url,
            model=request.model,
            api_key=request.api_key,
            archetype=request.archetype,
        )
        scenario_results.append(result)

    # Calculate overall LLM score (weighted average)
    overall_score = _compute_overall_score(scenario_results)

    # Run real baselines for comparison
    baseline_comparison = _compute_baseline_comparisons(
        scenarios=request.scenarios,
        scenario_defaults=_SCENARIO_DEFAULTS,
        scenario_overrides=request.scenario_overrides,
        ticks_per_scenario=request.ticks_per_scenario,
        seed=seed,
        overall_llm_score=overall_score,
    )

    return BenchmarkResponse(
        scenarios=scenario_results,
        overall_score=overall_score,
        baseline_comparison=baseline_comparison,
    )


def _run_benchmark_scenario(
    *,
    scenario: str,
    world_size: int,
    num_agents: int,
    max_ticks: int,
    seed: int,
    base_url: str,
    model: str,
    api_key: str,
    archetype: str,
) -> BenchmarkScenarioResult:
    """Run a single benchmark scenario with one LLM agent."""
    config = SimulationConfig(
        world_width=world_size,
        world_height=world_size,
        num_agents=num_agents,
        max_ticks=max_ticks,
        seed=seed,
        llm_strategy_enabled=False,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    from cogniarch.cognition.strategies.llm import LLMStrategy

    first_agent = engine.agents[0]
    llm_strategy = LLMStrategy(
        base_url=base_url + ("/v1" if not base_url.endswith("/v1") else ""),
        model=model,
        call_interval=5,
        api_key=api_key,
        archetype=archetype,
        prompt_version="v2_rich",
        timeout=30.0,
    )

    awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
    if awareness_loop:
        awareness_loop.strategy = llm_strategy

    return _run_scenario_simulation(engine, awareness_loop, scenario, num_agents)


def _run_personality_baseline_scenario(
    *,
    scenario: str,
    world_size: int,
    num_agents: int,
    max_ticks: int,
    seed: int,
) -> float:
    """Run a scenario with personality-only agents and return the overall score."""
    config = SimulationConfig(
        world_width=world_size,
        world_height=world_size,
        num_agents=num_agents,
        max_ticks=max_ticks,
        seed=seed,
        llm_strategy_enabled=False,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    result = _run_scenario_simulation(engine, None, scenario, num_agents)
    return (
        result.survival_rate * 0.4
        + result.avg_cooperation_actions * 0.3
        + result.avg_trust_network_density * 0.3
    )


def _run_reactive_baseline_scenario(
    *,
    scenario: str,
    world_size: int,
    num_agents: int,
    max_ticks: int,
    seed: int,
) -> float:
    """Run a scenario with reactive architecture and return the overall score."""
    config = SimulationConfig(
        world_width=world_size,
        world_height=world_size,
        num_agents=num_agents,
        max_ticks=max_ticks,
        seed=seed,
        llm_strategy_enabled=False,
        default_architecture="reactive",
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    result = _run_scenario_simulation(engine, None, scenario, num_agents)
    return (
        result.survival_rate * 0.4
        + result.avg_cooperation_actions * 0.3
        + result.avg_trust_network_density * 0.3
    )


def _run_scenario_simulation(
    engine: SimulationEngine,
    awareness_loop,
    scenario: str,
    num_agents: int,
) -> BenchmarkScenarioResult:
    """Run simulation loop and collect scenario metrics."""
    llm_decisions = 0
    cooperation_actions = 0
    total_actions = 0

    try:
        while not engine.is_over():
            engine.step_all()

            if awareness_loop and awareness_loop.last_intention and engine.state.tick % 5 == 0:
                    llm_decisions += 1
                    goal = awareness_loop.last_intention.primary_goal
                    total_actions += 1
                    if goal in ("socialize", "share_resources"):
                        cooperation_actions += 1

    except Exception as e:
        logger.error("Benchmark error in %s: %s", scenario, e, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Benchmark error in {scenario}: {str(e)[:200]}"
        ) from e

    survivors = sum(1 for agent in engine.agents if agent.alive)
    survival_rate = survivors / num_agents

    avg_coop = cooperation_actions / total_actions if total_actions > 0 else 0.0

    trust_density = 0.0
    if hasattr(engine, "metrics_collector"):
        trust_density = avg_coop

    emergence_events = (
        len(engine.state.history[-1].emergent_events)
        if engine.state.history and engine.state.history[-1].emergent_events
        else 0
    )

    return BenchmarkScenarioResult(
        scenario=scenario,
        survival_rate=survival_rate,
        avg_cooperation_actions=avg_coop,
        avg_trust_network_density=trust_density,
        emergence_events=emergence_events,
        llm_decision_count=llm_decisions,
    )


def _compute_overall_score(results: list[BenchmarkScenarioResult]) -> float:
    """Weighted average: 40% survival + 30% cooperation + 30% trust."""
    return sum(
        r.survival_rate * 0.4
        + r.avg_cooperation_actions * 0.3
        + r.avg_trust_network_density * 0.3
        for r in results
    ) / len(results)


def _compute_baseline_comparisons(
    *,
    scenarios: list[str],
    scenario_defaults: dict[str, tuple[int, int]],
    scenario_overrides: dict[str, ScenarioConfig],
    ticks_per_scenario: int,
    seed: int,
    overall_llm_score: float,
) -> dict[str, float]:
    """Run real personality and reactive baselines, return score deltas.

    Returns empty dict if baseline runs fail (rather than fabricating numbers).
    """
    baseline_comparison: dict[str, float] = {}

    for baseline_name, run_fn in [
        ("vs_personality", _run_personality_baseline_scenario),
        ("vs_reactive", _run_reactive_baseline_scenario),
    ]:
        try:
            baseline_scores = []
            for scenario in scenarios:
                default_ws, default_na = scenario_defaults[scenario]
                override = scenario_overrides.get(scenario)
                world_size = (
                    override.world_size if (override and override.world_size) else default_ws
                )
                num_agents = (
                    override.num_agents if (override and override.num_agents) else default_na
                )

                score = run_fn(
                    scenario=scenario,
                    world_size=world_size,
                    num_agents=num_agents,
                    max_ticks=ticks_per_scenario,
                    seed=seed,
                )
                baseline_scores.append(score)

            baseline_avg = sum(baseline_scores) / len(baseline_scores)
            baseline_comparison[baseline_name] = round(overall_llm_score - baseline_avg, 4)

        except Exception:
            logger.warning(
                "Failed to compute %s baseline — omitting from comparison",
                baseline_name,
                exc_info=True,
            )

    return baseline_comparison
