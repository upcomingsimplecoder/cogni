"""Tests for bayesian architecture registration and wiring."""

from cogniarch.awareness.architecture import build_awareness_loop, get_architectures
from cogniarch.awareness.bayesian_reflection import BayesianEvaluation
from cogniarch.awareness.deliberation import UncertaintyDeliberation
from cogniarch.cognition.strategies.bayesian_strategy import BayesianStrategy
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def test_bayesian_in_registry():
    archs = get_architectures()
    assert "bayesian" in archs
    assert archs["bayesian"].name == "bayesian"


def test_bayesian_components():
    archs = get_architectures()
    arch = archs["bayesian"]
    assert isinstance(arch.evaluation, BayesianEvaluation)
    assert isinstance(arch.deliberation, UncertaintyDeliberation)
    assert arch.strategy_factory is BayesianStrategy


def test_build_bayesian_awareness_loop():
    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine = SimulationEngine(config)
    from cogniarch.agents.archetypes import spawn_archetype
    agent = spawn_archetype(archetype_name="gatherer", agent_name="test_agent", engine=engine, x=5, y=5)
    loop = build_awareness_loop(agent, "bayesian")
    assert loop is not None
    assert isinstance(loop.strategy, BayesianStrategy)


def test_bayesian_tick_produces_expression():
    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine = SimulationEngine(config)
    from cogniarch.agents.archetypes import spawn_archetype
    agent = spawn_archetype(archetype_name="gatherer", agent_name="test_agent", engine=engine, x=5, y=5)
    loop = build_awareness_loop(agent, "bayesian")
    engine.registry.register_awareness_loop(agent.agent_id, loop)
    expression = loop.tick(engine)
    assert expression is not None
    assert expression.action is not None
