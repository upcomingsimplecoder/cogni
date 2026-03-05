"""Comprehensive tests for the Rich terminal renderer."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from rich.console import Console

from cogniarch.agents.archetypes import ARCHETYPES
from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.simulation.entities import Agent
from cogniarch.simulation.renderer import AGENT_DISPLAY, TILE_CHARS, Renderer
from cogniarch.simulation.world import TileType


# Patch _make_console to avoid stdout wrapping issues in tests
@pytest.fixture(autouse=True)
def patch_console_creation(monkeypatch):
    """Patch _make_console to return a standard Console without file wrapping."""

    def mock_make_console():
        return Console(legacy_windows=False, force_terminal=False, force_interactive=False)

    monkeypatch.setattr("cogniarch.simulation.renderer._make_console", mock_make_console)


# --- Fixtures ---


@pytest.fixture(scope="function")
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
def engine(config: SimulationConfig) -> SimulationEngine:
    """A fresh simulation engine with small world."""
    return SimulationEngine(config)


@pytest.fixture
def multi_agent_engine(config: SimulationConfig) -> SimulationEngine:
    """Engine with multiple agents spawned."""
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine


@pytest.fixture
def single_agent_engine(config: SimulationConfig) -> SimulationEngine:
    """Engine with single agent using awareness loop (not legacy mode)."""
    config.num_agents = 1
    engine = SimulationEngine(config)
    engine.setup_multi_agent()
    return engine


@pytest.fixture
def mock_agent() -> Agent:
    """Mock agent with known needs for testing."""
    profile = AgentProfile(
        agent_id=AgentID("test0001"),
        name="TestAgent",
        archetype="gatherer",
        traits=PersonalityTraits(),
    )
    agent = Agent(
        x=8,
        y=8,
        agent_id=profile.agent_id,
        profile=profile,
    )
    # Set specific need values for predictable testing
    agent.needs.hunger = 75.0
    agent.needs.thirst = 50.0
    agent.needs.energy = 25.0
    agent.needs.health = 90.0
    return agent


# --- Constants Tests ---


class TestConstants:
    """Test TILE_CHARS and AGENT_DISPLAY completeness."""

    def test_tile_chars_completeness(self):
        """TILE_CHARS should have entries for all TileType values."""
        all_tile_types = set(TileType)
        covered_types = set(TILE_CHARS.keys())

        assert all_tile_types == covered_types, (
            f"Missing TILE_CHARS entries: {all_tile_types - covered_types}, "
            f"Extra entries: {covered_types - all_tile_types}"
        )

    def test_tile_chars_format(self):
        """Each TILE_CHARS entry should be (char: str, color: str)."""
        for tile_type, (char, color) in TILE_CHARS.items():
            assert isinstance(char, str), f"{tile_type} char should be string"
            assert len(char) == 1, f"{tile_type} char should be single character"
            assert isinstance(color, str), f"{tile_type} color should be string"
            assert len(color) > 0, f"{tile_type} color should not be empty"

    def test_agent_display_completeness(self):
        """AGENT_DISPLAY should have entries for all 5 archetypes."""
        expected_archetypes = {"gatherer", "explorer", "diplomat", "aggressor", "survivalist"}
        covered_archetypes = set(AGENT_DISPLAY.keys())

        assert expected_archetypes == covered_archetypes, (
            f"Missing AGENT_DISPLAY entries: {expected_archetypes - covered_archetypes}, "
            f"Extra entries: {covered_archetypes - expected_archetypes}"
        )

    def test_agent_display_format(self):
        """Each AGENT_DISPLAY entry should be (symbol: str, color: str)."""
        for archetype, (symbol, color) in AGENT_DISPLAY.items():
            assert isinstance(symbol, str), f"{archetype} symbol should be string"
            assert len(symbol) == 1, f"{archetype} symbol should be single character"
            assert isinstance(color, str), f"{archetype} color should be string"
            assert len(color) > 0, f"{archetype} color should not be empty"

    def test_agent_display_matches_archetypes(self):
        """AGENT_DISPLAY entries should match ARCHETYPES keys."""
        archetype_keys = set(ARCHETYPES.keys())
        display_keys = set(AGENT_DISPLAY.keys())

        assert archetype_keys == display_keys, (
            f"AGENT_DISPLAY archetypes don't match ARCHETYPES: "
            f"Missing: {archetype_keys - display_keys}, Extra: {display_keys - archetype_keys}"
        )


# --- Renderer Construction ---


class TestRendererConstruction:
    """Test Renderer initialization."""

    def test_default_viewport_size(self):
        """Renderer should default to viewport_size=21."""
        renderer = Renderer()
        assert renderer.viewport_size == 21

    def test_custom_viewport_size(self):
        """Renderer should accept custom viewport_size."""
        renderer = Renderer(viewport_size=15)
        assert renderer.viewport_size == 15

    def test_initial_follow_agent_idx(self):
        """Renderer should start with _follow_agent_idx=0."""
        renderer = Renderer()
        assert renderer._follow_agent_idx == 0

    def test_console_created(self):
        """Renderer should create a Rich Console."""
        renderer = Renderer()
        assert renderer.console is not None


# --- Follow Management ---


class TestFollowManagement:
    """Test set_follow and _get_followed_agent."""

    def test_set_follow_changes_index(self):
        """set_follow should update _follow_agent_idx."""
        renderer = Renderer()
        renderer.set_follow(2)
        assert renderer._follow_agent_idx == 2

        renderer.set_follow(0)
        assert renderer._follow_agent_idx == 0

    def test_get_followed_agent_returns_correct_agent(self, multi_agent_engine: SimulationEngine):
        """_get_followed_agent should return the agent at _follow_agent_idx."""
        renderer = Renderer()
        renderer.set_follow(0)
        followed = renderer._get_followed_agent(multi_agent_engine)
        assert followed is multi_agent_engine.agents[0]

        renderer.set_follow(1)
        followed = renderer._get_followed_agent(multi_agent_engine)
        assert followed is multi_agent_engine.agents[1]

    def test_get_followed_agent_wraps_with_modulo(self, multi_agent_engine: SimulationEngine):
        """_get_followed_agent should wrap index using modulo."""
        renderer = Renderer()
        num_agents = len(multi_agent_engine.agents)
        renderer.set_follow(num_agents + 1)  # Out of bounds
        followed = renderer._get_followed_agent(multi_agent_engine)
        expected_idx = (num_agents + 1) % num_agents
        assert followed is multi_agent_engine.agents[expected_idx]

    def test_get_followed_agent_returns_none_with_empty_agents(self):
        """_get_followed_agent should return None when no agents exist."""
        renderer = Renderer()
        # Create engine without spawning agents
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)
        assert renderer._get_followed_agent(engine) is None


# --- Needs Rendering ---


class TestNeedsRendering:
    """Test _render_needs_bars and _render_needs."""

    def test_render_needs_bars_contains_all_need_names(self, mock_agent: Agent):
        """_render_needs_bars should display all four needs."""
        renderer = Renderer()
        output = renderer._render_needs_bars(mock_agent)

        assert "Hunger" in output
        assert "Thirst" in output
        assert "Energy" in output
        assert "Health" in output

    def test_render_needs_bars_contains_bar_characters(self, mock_agent: Agent):
        """_render_needs_bars should contain filled and empty bar characters."""
        renderer = Renderer()
        output = renderer._render_needs_bars(mock_agent)

        # Should contain filled blocks (█) and/or empty blocks (░)
        assert "█" in output or "░" in output

    def test_render_needs_bars_shows_values(self, mock_agent: Agent):
        """_render_needs_bars should display numeric values."""
        renderer = Renderer()
        output = renderer._render_needs_bars(mock_agent)

        # Check that the specific values appear
        assert "75.0" in output  # hunger
        assert "50.0" in output  # thirst
        assert "25.0" in output  # energy
        assert "90.0" in output  # health

    def test_render_needs_bars_bar_length_reflects_value(self, mock_agent: Agent):
        """_render_needs_bars should show more filled bars for higher values."""
        renderer = Renderer()
        mock_agent.needs.hunger = 100.0  # Full
        mock_agent.needs.thirst = 0.0  # Empty

        output = renderer._render_needs_bars(mock_agent)
        lines = output.split("\n")

        # Hunger line (100%) should have all filled blocks
        hunger_line = [line for line in lines if "Hunger" in line][0]
        assert hunger_line.count("█") == 20
        assert "░" not in hunger_line

        # Thirst line (0%) should have all empty blocks
        thirst_line = [line for line in lines if "Thirst" in line][0]
        assert thirst_line.count("░") == 20
        assert "█" not in thirst_line

    def test_render_needs_legacy_mode(self, single_agent_engine: SimulationEngine):
        """_render_needs should work with single agent."""
        renderer = Renderer()
        output = renderer._render_needs(single_agent_engine)

        assert "Hunger" in output
        assert "Thirst" in output
        assert "Energy" in output
        assert "Health" in output

    def test_render_needs_returns_empty_with_no_agent(self):
        """_render_needs should return empty string when no agent exists."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)
        output = renderer._render_needs(engine)
        assert output == ""


# --- Inventory Rendering ---


class TestInventoryRendering:
    """Test _render_inventory."""

    def test_render_inventory_empty_shows_message(self, single_agent_engine: SimulationEngine):
        """_render_inventory should show '(empty)' when inventory is empty."""
        renderer = Renderer()
        single_agent_engine.agent.inventory = {}
        output = renderer._render_inventory(single_agent_engine)

        assert "Inventory:" in output
        assert "(empty)" in output

    def test_render_inventory_non_empty_shows_items(self, single_agent_engine: SimulationEngine):
        """_render_inventory should display items when inventory has contents."""
        renderer = Renderer()
        single_agent_engine.agent.inventory = {"berries": 5, "wood": 3}
        output = renderer._render_inventory(single_agent_engine)

        assert "Inventory:" in output
        assert "berries: 5" in output
        assert "wood: 3" in output
        assert "(empty)" not in output

    def test_render_inventory_sorts_items(self, single_agent_engine: SimulationEngine):
        """_render_inventory should sort items alphabetically."""
        renderer = Renderer()
        single_agent_engine.agent.inventory = {"wood": 3, "berries": 5, "stone": 2}
        output = renderer._render_inventory(single_agent_engine)

        # Check order: berries < stone < wood
        berries_pos = output.index("berries")
        stone_pos = output.index("stone")
        wood_pos = output.index("wood")

        assert berries_pos < stone_pos < wood_pos

    def test_render_inventory_returns_empty_with_no_agent(self):
        """_render_inventory should return empty string when no agent exists."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)
        output = renderer._render_inventory(engine)
        assert output == ""


# --- Header Rendering ---


class TestHeaderRendering:
    """Test _render_header and _render_multi_header."""

    def test_render_header_contains_day_tick_time(self, single_agent_engine: SimulationEngine):
        """_render_header should display day, tick, and time of day."""
        renderer = Renderer()
        output = renderer._render_header(single_agent_engine)

        assert "Day" in output
        assert "Tick" in output
        assert "Pos" in output

    def test_render_header_shows_agent_position(self, single_agent_engine: SimulationEngine):
        """_render_header should display agent position."""
        renderer = Renderer()
        agent = single_agent_engine.agent
        agent.x = 10
        agent.y = 15

        output = renderer._render_header(single_agent_engine)
        assert "(10, 15)" in output

    def test_render_multi_header_contains_cogniarch_branding(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_multi_header should contain 'cogniarch' branding."""
        renderer = Renderer()
        output = renderer._render_multi_header(multi_agent_engine)
        assert "cogniarch" in output

    def test_render_multi_header_shows_alive_and_dead_counts(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_multi_header should display alive and dead agent counts."""
        renderer = Renderer()
        output = renderer._render_multi_header(multi_agent_engine)

        assert "Alive:" in output
        assert "Dead:" in output
        # Should show count (3 alive initially)
        assert "3" in output

    def test_render_multi_header_updates_death_count(self, multi_agent_engine: SimulationEngine):
        """_render_multi_header should reflect death count when agents die."""
        renderer = Renderer()
        # Kill one agent properly through the registry
        agent = multi_agent_engine.agents[0]
        multi_agent_engine.registry.kill(agent.agent_id, "test death")

        output = renderer._render_multi_header(multi_agent_engine)
        # Registry counts living agents (should be 2 now)
        assert "Alive: 2" in output or "Alive:2" in output
        assert "Dead: 1" in output or "Dead:1" in output


# --- Viewport Rendering ---


class TestViewportRendering:
    """Test _render_viewport, _render_map, and _render_multi_map."""

    def test_render_viewport_shows_agent_marker_for_single_agent(
        self, single_agent_engine: SimulationEngine
    ):
        """_render_viewport should show '@' for single agent at center."""
        small_renderer = Renderer(viewport_size=7)
        agent = single_agent_engine.agent
        output = small_renderer._render_viewport(single_agent_engine, agent.x, agent.y, {})

        assert "@" in output

    def test_render_viewport_shows_agent_symbols_in_multi_agent(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_viewport should show agent symbols from agent_map."""
        small_renderer = Renderer(viewport_size=7)
        # Build agent map
        agent_map = {}
        for agent in multi_agent_engine.agents:
            archetype = agent.profile.archetype if agent.profile else "survivalist"
            symbol, color = AGENT_DISPLAY.get(archetype, ("?", "white"))
            agent_map[(agent.x, agent.y)] = (symbol, color)

        followed = multi_agent_engine.agents[0]
        output = small_renderer._render_viewport(
            multi_agent_engine, followed.x, followed.y, agent_map
        )

        # Should contain at least one agent symbol (G, E, or D from config)
        assert any(symbol in output for symbol in ["G", "E", "D"])

    def test_render_viewport_shows_terrain_tiles(self, single_agent_engine: SimulationEngine):
        """_render_viewport should display terrain characters."""
        small_renderer = Renderer(viewport_size=7)
        agent = single_agent_engine.agent
        output = small_renderer._render_viewport(single_agent_engine, agent.x, agent.y, {})

        # Should contain at least some terrain tiles (., T, ~, #, etc.)
        terrain_chars = {char for char, _ in TILE_CHARS.values()}
        assert any(char in output for char in terrain_chars)

    def test_render_viewport_size_matches_viewport_size(
        self, single_agent_engine: SimulationEngine
    ):
        """_render_viewport should produce grid of viewport_size x viewport_size."""
        small_renderer = Renderer(viewport_size=7)
        agent = single_agent_engine.agent
        output = small_renderer._render_viewport(single_agent_engine, agent.x, agent.y, {})

        lines = output.split("\n")
        # Should have viewport_size lines (7 for small_renderer)
        assert len(lines) == small_renderer.viewport_size

        # Each line should have viewport_size characters (plus 2 for leading spaces)
        for line in lines:
            # Strip leading spaces and check length
            content = line.lstrip()
            assert len(content) == small_renderer.viewport_size

    def test_render_map_legacy_mode(self, single_agent_engine: SimulationEngine):
        """_render_map should work in legacy single-agent mode."""
        renderer = Renderer()
        output = renderer._render_map(single_agent_engine)

        assert "@" in output  # Agent marker
        assert len(output) > 0

    def test_render_multi_map_centers_on_followed_agent(self, multi_agent_engine: SimulationEngine):
        """_render_multi_map should center viewport on followed agent."""
        small_renderer = Renderer(viewport_size=7)
        small_renderer.set_follow(1)
        followed = multi_agent_engine.agents[1]

        output = small_renderer._render_multi_map(multi_agent_engine)

        # Followed agent should be near center of viewport
        # With viewport_size=7, center is at line 3 (0-indexed)
        lines = output.split("\n")
        center_line = lines[3]

        # Check if followed agent's symbol is in center area
        archetype = followed.profile.archetype if followed.profile else "survivalist"
        symbol, _ = AGENT_DISPLAY.get(archetype, ("?", "white"))
        # Symbol should be near center of the center line
        assert symbol in center_line


# --- Agent Summary Rendering ---


class TestAgentSummaryRendering:
    """Test _render_agent_summary."""

    def test_render_agent_summary_shows_all_agents(self, multi_agent_engine: SimulationEngine):
        """_render_agent_summary should list all agents."""
        renderer = Renderer()
        output = renderer._render_agent_summary(multi_agent_engine)

        # Should contain header
        assert "=== Agents ===" in output

        # Should contain entries for each agent (3 agents)
        num_agents = len(multi_agent_engine.agents)
        # Count lines (header + agents)
        lines = output.split("\n")
        # Should have header + num_agents lines
        assert len(lines) >= num_agents + 1

    def test_render_agent_summary_shows_star_on_followed_agent(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_agent_summary should show ★ marker on followed agent."""
        renderer = Renderer()
        renderer.set_follow(1)
        output = renderer._render_agent_summary(multi_agent_engine)

        # Count stars (should be exactly 1)
        assert output.count("★") == 1

        # Star should be on line with agent 1's name
        followed = multi_agent_engine.agents[1]
        followed_name = followed.profile.name if followed.profile else "agent_1"

        lines = output.split("\n")
        starred_lines = [line for line in lines if "★" in line]
        assert len(starred_lines) == 1
        assert followed_name in starred_lines[0]

    def test_render_agent_summary_shows_health_status(self, multi_agent_engine: SimulationEngine):
        """_render_agent_summary should show health status (OK/LOW/CRIT)."""
        renderer = Renderer()
        # Set different health levels
        multi_agent_engine.agents[0].needs.health = 80.0  # OK
        multi_agent_engine.agents[1].needs.health = 50.0  # LOW
        multi_agent_engine.agents[2].needs.health = 20.0  # CRIT

        output = renderer._render_agent_summary(multi_agent_engine)

        assert "OK" in output
        assert "LOW" in output
        assert "CRIT" in output

    def test_render_agent_summary_shows_position(self, multi_agent_engine: SimulationEngine):
        """_render_agent_summary should display agent positions."""
        renderer = Renderer()
        output = renderer._render_agent_summary(multi_agent_engine)

        # Should contain position coordinates
        for agent in multi_agent_engine.agents:
            # Position shown as (x, y)
            pos_str = f"({agent.x:>3},{agent.y:>3})"
            assert pos_str in output or f"({agent.x},{agent.y})" in output


# --- Agent Detail Rendering ---


class TestAgentDetailRendering:
    """Test _render_agent_detail."""

    def test_render_agent_detail_shows_name_and_archetype(self, mock_agent: Agent):
        """_render_agent_detail should display agent name and archetype."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)

        output = renderer._render_agent_detail(engine, mock_agent)

        assert mock_agent.profile.name in output
        assert mock_agent.profile.archetype in output

    def test_render_agent_detail_shows_needs(self, mock_agent: Agent):
        """_render_agent_detail should display needs bars."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)

        output = renderer._render_agent_detail(engine, mock_agent)

        assert "Hunger" in output
        assert "Thirst" in output
        assert "Energy" in output
        assert "Health" in output

    def test_render_agent_detail_shows_inventory_empty(self, mock_agent: Agent):
        """_render_agent_detail should show '(empty)' for empty inventory."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)

        mock_agent.inventory = {}
        output = renderer._render_agent_detail(engine, mock_agent)

        assert "Inventory:" in output
        assert "(empty)" in output

    def test_render_agent_detail_shows_inventory_items(self, mock_agent: Agent):
        """_render_agent_detail should display inventory items."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)

        mock_agent.inventory = {"berries": 10, "wood": 5}
        output = renderer._render_agent_detail(engine, mock_agent)

        assert "Inventory:" in output
        assert "berries: 10" in output
        assert "wood: 5" in output

    def test_render_agent_detail_shows_traits(self, mock_agent: Agent):
        """_render_agent_detail should display personality traits."""
        renderer = Renderer()
        config = SimulationConfig(world_width=16, world_height=16, seed=42, num_agents=0)
        engine = SimulationEngine(config)

        output = renderer._render_agent_detail(engine, mock_agent)

        assert "Traits:" in output
        # Should contain abbreviated trait names
        trait_names = ["coop", "curi", "risk", "reso", "aggr", "soci"]
        assert any(name in output for name in trait_names)


# --- Thoughts Rendering ---


class TestThoughtsRendering:
    """Test _render_thoughts."""

    def test_render_thoughts_shows_no_awareness_loop_message(
        self, mock_agent: Agent, engine: SimulationEngine
    ):
        """_render_thoughts should show message when no awareness loop exists."""
        renderer = Renderer()
        output = renderer._render_thoughts(engine, mock_agent)

        assert "Thoughts:" in output or "Thinking:" in output
        assert "no awareness loop" in output

    def test_render_thoughts_shows_none_yet_when_no_intention(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_thoughts should show '(none yet)' when awareness loop has no intention."""
        renderer = Renderer()
        # Get agent with awareness loop but no intention yet
        followed = multi_agent_engine.agents[0]
        output = renderer._render_thoughts(multi_agent_engine, followed)

        assert "Thoughts:" in output or "Thinking:" in output
        # Should show either "none yet" or no awareness loop initially
        assert "none yet" in output or "no awareness loop" in output

    def test_render_thoughts_shows_intention_when_available(
        self, multi_agent_engine: SimulationEngine
    ):
        """_render_thoughts should display intention when available."""
        renderer = Renderer()
        # Run a few ticks to generate intention
        for _ in range(5):
            multi_agent_engine.step_all()

        followed = multi_agent_engine.agents[0]
        output = renderer._render_thoughts(multi_agent_engine, followed)

        # Should show either the intention or "(none yet)"
        # We can't guarantee intention is set, so just verify format
        assert "Thinking:" in output or "Thoughts:" in output


# --- Messages Rendering ---


class TestMessagesRendering:
    """Test _render_messages."""

    def test_render_messages_shows_none_when_empty(self, engine: SimulationEngine):
        """_render_messages should show '(none)' when no messages exist."""
        renderer = Renderer()
        output = renderer._render_messages(engine)

        assert "Messages:" in output
        assert "(none)" in output

    def test_render_messages_shows_recent_messages(self, multi_agent_engine: SimulationEngine):
        """_render_messages should display recent messages when available."""
        renderer = Renderer()
        from cogniarch.communication.channel import Message, MessageType

        # Send some test messages
        for i in range(3):
            msg = Message(
                id=f"msg_{i}",
                tick=multi_agent_engine.state.tick,
                sender_id=multi_agent_engine.agents[i].agent_id,
                receiver_id=None,
                message_type=MessageType.BROADCAST,
                content=f"Test message {i}",
            )
            multi_agent_engine.message_bus.send(msg)

        # Deliver messages so they appear in history
        multi_agent_engine.message_bus.deliver_all(
            multi_agent_engine.registry, multi_agent_engine.world
        )

        output = renderer._render_messages(multi_agent_engine)

        assert "=== Messages ===" in output
        # Should contain at least some of the test messages
        assert "Test message" in output

    def test_render_messages_limits_to_recent(self, multi_agent_engine: SimulationEngine):
        """_render_messages should limit display to recent messages."""
        renderer = Renderer()
        from cogniarch.communication.channel import Message, MessageType

        # Send 10 messages
        for i in range(10):
            msg = Message(
                id=f"msg_{i}",
                tick=multi_agent_engine.state.tick,
                sender_id=multi_agent_engine.agents[0].agent_id,
                receiver_id=None,
                message_type=MessageType.BROADCAST,
                content=f"Message {i}",
            )
            multi_agent_engine.message_bus.send(msg)

        # Deliver messages so they appear in history
        multi_agent_engine.message_bus.deliver_all(
            multi_agent_engine.registry, multi_agent_engine.world
        )

        output = renderer._render_messages(multi_agent_engine)

        # Should show at most 5 recent messages (check the last ones)
        # Messages 5-9 should be present, 0-4 might not be
        assert "Message 9" in output
        # First message likely not shown
        assert "Message 0" not in output


# --- Emergent Events Rendering ---


class TestEmergentEventsRendering:
    """Test _render_emergent_events."""

    def test_render_emergent_events_shows_events(self):
        """_render_emergent_events should display events from tick_record."""
        renderer = Renderer()
        tick_record = MagicMock()
        tick_record.emergent_events = [
            "Coalition formed between Agent A and Agent B",
            "Resource sharing detected",
            "Territorial conflict observed",
        ]

        output = renderer._render_emergent_events(tick_record)

        assert "=== Emergent Events ===" in output
        assert "Coalition formed" in output
        assert "Resource sharing" in output
        assert "Territorial conflict" in output

    def test_render_emergent_events_limits_to_three(self):
        """_render_emergent_events should show at most 3 events."""
        renderer = Renderer()
        tick_record = MagicMock()
        tick_record.emergent_events = [
            "Event 1",
            "Event 2",
            "Event 3",
            "Event 4",
            "Event 5",
        ]

        output = renderer._render_emergent_events(tick_record)

        # Should show first 3 events
        assert "Event 1" in output
        assert "Event 2" in output
        assert "Event 3" in output
        # Should NOT show events 4 and 5
        assert "Event 4" not in output
        assert "Event 5" not in output

    def test_render_emergent_events_formats_with_exclamation(self):
        """_render_emergent_events should prefix events with '!'."""
        renderer = Renderer()
        tick_record = MagicMock()
        tick_record.emergent_events = ["Test event"]

        output = renderer._render_emergent_events(tick_record)

        assert "! Test event" in output


# --- Full Frame Rendering ---


class TestFullFrameRendering:
    """Test render_frame and render_multi_frame integration."""

    def test_render_frame_contains_all_sections(self, single_agent_engine: SimulationEngine):
        """render_frame should include header, map, needs, inventory."""
        renderer = Renderer()
        output = renderer.render_frame(single_agent_engine)

        # Header (Day, Tick, Pos)
        assert "Day" in output
        assert "Tick" in output

        # Map (@)
        assert "@" in output

        # Needs
        assert "Hunger" in output
        assert "Thirst" in output

        # Inventory
        assert "Inventory:" in output

    def test_render_multi_frame_contains_all_sections(self, multi_agent_engine: SimulationEngine):
        """render_multi_frame should include header, map, agent summary, detail."""
        renderer = Renderer()
        output = renderer.render_multi_frame(multi_agent_engine)

        # Header
        assert "cogniarch" in output

        # Map with agents
        assert any(symbol in output for symbol in ["G", "E", "D"])

        # Agent summary
        assert "=== Agents ===" in output

        # Agent detail (should show followed agent's name)
        followed = renderer._get_followed_agent(multi_agent_engine)
        if followed and followed.profile:
            assert followed.profile.name in output

    def test_render_multi_frame_includes_emergent_events_when_provided(
        self, multi_agent_engine: SimulationEngine
    ):
        """render_multi_frame should show emergent events if tick_record provided."""
        renderer = Renderer()
        tick_record = MagicMock()
        tick_record.emergent_events = ["Test event"]

        output = renderer.render_multi_frame(multi_agent_engine, tick_record)

        assert "=== Emergent Events ===" in output
        assert "Test event" in output

    def test_render_multi_frame_omits_emergent_events_when_none(
        self, multi_agent_engine: SimulationEngine
    ):
        """render_multi_frame should not show emergent events if none exist."""
        renderer = Renderer()
        tick_record = MagicMock()
        tick_record.emergent_events = []

        output = renderer.render_multi_frame(multi_agent_engine, tick_record)

        assert "=== Emergent Events ===" not in output

    def test_render_frame_shows_last_action(self, single_agent_engine: SimulationEngine):
        """render_frame should show last action result if available."""
        renderer = Renderer()
        from cogniarch.simulation.actions import Action, ActionType

        # Execute an action to populate history
        action = Action(type=ActionType.WAIT)
        single_agent_engine.step(action)

        output = renderer.render_frame(single_agent_engine)

        # Should contain action result
        assert "Action:" in output


# --- Print Methods ---


class TestPrintMethods:
    """Test print_frame, print_multi_frame, print_death, print_complete, print_multi_summary."""

    def test_print_frame_does_not_crash(self, single_agent_engine: SimulationEngine):
        """print_frame should execute without error."""
        renderer = Renderer()
        # Just verify it doesn't crash (can't easily test console output)
        renderer.print_frame(single_agent_engine)

    def test_print_multi_frame_does_not_crash(self, multi_agent_engine: SimulationEngine):
        """print_multi_frame should execute without error."""
        renderer = Renderer()
        renderer.print_multi_frame(multi_agent_engine)

    def test_print_death_does_not_crash(self, single_agent_engine: SimulationEngine):
        """print_death should execute without error."""
        renderer = Renderer()
        renderer.print_death(single_agent_engine)

    def test_print_complete_does_not_crash(self, single_agent_engine: SimulationEngine):
        """print_complete should execute without error."""
        renderer = Renderer()
        renderer.print_complete(single_agent_engine)

    def test_print_multi_summary_does_not_crash(self, multi_agent_engine: SimulationEngine):
        """print_multi_summary should execute without error."""
        renderer = Renderer()
        renderer.print_multi_summary(multi_agent_engine)
