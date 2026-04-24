"""Shared test fixtures for the cogniarch test suite."""

from __future__ import annotations

import pytest

from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits
from cogniarch.agents.registry import AgentRegistry
from cogniarch.communication.channel import MessageBus
from cogniarch.config import SimulationConfig
from cogniarch.memory.episodic import EpisodicMemory
from cogniarch.memory.social import SocialMemory
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.simulation.entities import Agent
from cogniarch.simulation.world import TileType, World


@pytest.fixture
def config() -> SimulationConfig:
    """Default config with small world for fast tests."""
    return SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        max_ticks=100,
        num_agents=3,
        agent_archetypes=["gatherer", "explorer", "diplomat"],
    )


@pytest.fixture
def world(config: SimulationConfig) -> World:
    """16x16 world with seed 42."""
    return World(config.world_width, config.world_height, config.seed)


@pytest.fixture
def traits() -> PersonalityTraits:
    """Default (balanced) personality traits."""
    return PersonalityTraits()


@pytest.fixture
def agent_id() -> AgentID:
    """A deterministic agent ID for testing."""
    return AgentID("test0001")


@pytest.fixture
def profile(agent_id: AgentID, traits: PersonalityTraits) -> AgentProfile:
    """A test agent profile."""
    return AgentProfile(
        agent_id=agent_id,
        name="test_agent",
        archetype="survivalist",
        traits=traits,
    )


@pytest.fixture
def agent(profile: AgentProfile) -> Agent:
    """A test agent at (8,8) with default needs."""
    return Agent(
        x=8,
        y=8,
        agent_id=profile.agent_id,
        profile=profile,
    )


@pytest.fixture
def engine(config: SimulationConfig) -> SimulationEngine:
    """A fresh simulation engine with small world."""
    return SimulationEngine(config)


@pytest.fixture
def registry(engine: SimulationEngine) -> AgentRegistry:
    """The engine's agent registry."""
    return engine.registry


@pytest.fixture
def message_bus() -> MessageBus:
    """A fresh message bus."""
    return MessageBus()


@pytest.fixture
def episodic_memory() -> EpisodicMemory:
    """A fresh episodic memory."""
    return EpisodicMemory()


@pytest.fixture
def social_memory() -> SocialMemory:
    """A fresh social memory."""
    return SocialMemory()


def find_non_water_pos(world: World) -> tuple[int, int]:
    """Find any non-water tile position in the world."""
    for y in range(world.height):
        for x in range(world.width):
            tile = world.get_tile(x, y)
            if tile is not None and tile.type != TileType.WATER:
                return (x, y)
    raise RuntimeError("No non-water tile in test world")


def spawn_test_agent(
    engine: SimulationEngine,
    name: str = "test",
    archetype: str = "survivalist",
    x: int | None = None,
    y: int | None = None,
    traits: PersonalityTraits | None = None,
) -> Agent:
    """Spawn a test agent on the engine with full awareness loop + memory."""
    from cogniarch.agents.archetypes import find_valid_spawn, spawn_archetype

    if x is None or y is None:
        x, y = find_valid_spawn(engine.world)

    return spawn_archetype(
        archetype_name=archetype,
        agent_name=name,
        engine=engine,
        x=x,
        y=y,
    )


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


@pytest.fixture
def single_agent_engine(config: SimulationConfig) -> SimulationEngine:
    """Create an engine with a single agent (replaces setup_legacy_mode).

    This uses setup_multi_agent() with num_agents=1, giving the agent
    a full awareness loop. Tests that need legacy mode behavior should
    call setup_legacy_mode() explicitly and document why.
    """
    config.num_agents = 1
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine
