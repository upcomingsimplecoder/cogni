"""Tests for affective architecture registration."""

from cogniarch.awareness.architecture import get_architectures, build_awareness_loop
from cogniarch.agents.archetypes import spawn_archetype
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def test_affective_in_registry():
    archs = get_architectures()
    assert "affective" in archs


def test_affective_architecture_components():
    archs = get_architectures()
    arch = archs["affective"]
    assert arch.name == "affective"
    assert arch.evaluation is not None
    assert arch.deliberation is not None


def test_build_awareness_loop_affective():
    config = SimulationConfig(num_agents=0, max_ticks=10, world_width=16, world_height=16)
    engine = SimulationEngine(config)
    agent = spawn_archetype("survivalist", "test", engine, x=5, y=5)
    loop = build_awareness_loop(agent, "affective")
    assert loop is not None


def test_serializer_state_factories_has_affective():
    config = SimulationConfig(
        num_agents=2, max_ticks=20, world_width=16, world_height=16,
        default_architecture="affective", seed=42,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    for _ in range(5):
        if engine.is_over():
            break
        engine.step_all()

    from cogniarch.persistence.serializer import StateSerializer
    serializer = StateSerializer()
    data = serializer.serialize(engine)
    assert "cognitive_states" in data
