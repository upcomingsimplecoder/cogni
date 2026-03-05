"""Tests for SimulationEngine tick loop behavior.

Tests the multi-agent tick loop: action execution, needs decay,
death detection, resource regeneration, and tick record generation.
"""

from cogniarch.config import SimulationConfig
from cogniarch.simulation.actions import Action, ActionType, Direction
from cogniarch.simulation.engine import SimulationEngine


class TestEngineTick:
    """Test engine tick loop mechanics."""

    def test_step_all_returns_tick_record(self, engine):
        """step_all() returns TickRecord with incremented tick."""
        engine.setup_multi_agent()
        initial_tick = engine.state.tick

        record = engine.step_all()

        assert record.tick == initial_tick + 1
        assert engine.state.tick == initial_tick + 1

    def test_step_all_creates_agent_records(self, engine):
        """Each living agent gets an AgentTickRecord."""
        engine.setup_multi_agent()
        num_agents = len(engine.agents)

        record = engine.step_all()

        assert len(record.agent_records) == num_agents
        for agent_record in record.agent_records:
            assert agent_record.agent_id is not None
            assert agent_record.action is not None
            assert agent_record.result is not None

    def test_agent_record_tracks_needs_before_after(self, engine):
        """AgentTickRecords contain needs_before and needs_after."""
        engine.setup_multi_agent()

        record = engine.step_all()

        for agent_record in record.agent_records:
            assert "hunger" in agent_record.needs_before
            assert "thirst" in agent_record.needs_before
            assert "energy" in agent_record.needs_before
            assert "health" in agent_record.needs_before

            assert "hunger" in agent_record.needs_after
            assert "thirst" in agent_record.needs_after
            assert "energy" in agent_record.needs_after
            assert "health" in agent_record.needs_after

    def test_needs_decay_per_tick(self, engine):
        """Hunger, thirst, energy decrease each tick."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, num_agents=1,
            hunger_decay=2.0, thirst_decay=3.0, energy_decay=1.5,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        agent = engine.agents[0]
        initial_hunger = agent.needs.hunger
        initial_thirst = agent.needs.thirst
        initial_energy = agent.needs.energy

        engine.step_all()

        assert agent.needs.hunger < initial_hunger
        assert agent.needs.thirst < initial_thirst
        assert agent.needs.energy < initial_energy

    def test_death_when_hunger_zero(self, engine):
        """Agent dies when hunger reaches 0."""
        engine.setup_multi_agent()
        agent = engine.agents[0]
        # Remove food, force hunger to 0
        agent.inventory.clear()
        agent.needs.hunger = 0.0

        engine.step_all()

        assert not agent.needs.is_alive()
        assert agent not in engine.agents

    def test_death_when_thirst_zero(self, engine):
        """Agent dies when thirst reaches 0."""
        engine.setup_multi_agent()
        agent = engine.agents[0]
        # Remove water, force thirst to 0
        agent.inventory.clear()
        agent.needs.thirst = 0.0

        engine.step_all()

        assert not agent.needs.is_alive()
        assert agent not in engine.agents

    def test_is_over_all_dead(self, engine):
        """is_over() returns True when all agents dead."""
        engine.setup_multi_agent()
        for agent in list(engine.agents):
            engine.registry.kill(agent.agent_id, "test")

        assert engine.is_over() is True

    def test_is_over_max_ticks(self, engine):
        """is_over() returns True when max_ticks reached."""
        engine.setup_multi_agent()
        engine.state.tick = engine.config.max_ticks

        assert engine.is_over() is True

    def test_is_over_running(self, engine):
        """is_over() returns False when simulation running normally."""
        engine.setup_multi_agent()
        engine.state.tick = 10

        assert engine.is_over() is False

    def test_empty_tick_when_no_living_agents(self, engine):
        """Empty tick record when no living agents."""
        engine.setup_multi_agent()
        for agent in list(engine.agents):
            engine.registry.kill(agent.agent_id, "test")

        record = engine.step_all()

        assert record.tick == engine.state.tick
        assert len(record.agent_records) == 0

    def test_resource_regeneration_per_tick(self, world):
        """Resources regenerate each tick via tick_resources()."""
        # Find a berry bush and deplete it
        berry_tile = None
        for row in world.tiles:
            for tile in row:
                for res in tile.resources:
                    if res.kind == "berry_bush" and res.quantity > 0:
                        berry_tile = tile
                        break
                if berry_tile:
                    break
            if berry_tile:
                break

        assert berry_tile is not None
        berry_resource = None
        for res in berry_tile.resources:
            if res.kind == "berry_bush":
                berry_resource = res
                break

        berry_resource.harvest(berry_resource.quantity)  # Deplete
        assert berry_resource.quantity == 0

        # Tick many times — should eventually regenerate
        regenerated = False
        for _ in range(100):
            world.tick_resources()
            if berry_resource.quantity > 0:
                regenerated = True
                break

        assert regenerated, "Resource should regenerate after ticking"

    def test_step_all_updates_history(self, engine):
        """step_all() appends to simulation history."""
        engine.setup_multi_agent()
        initial_len = len(engine.state.history)

        engine.step_all()

        assert len(engine.state.history) == initial_len + 1

    def test_action_has_result(self, engine):
        """Each agent record has an action result."""
        engine.setup_multi_agent()

        record = engine.step_all()

        for agent_record in record.agent_records:
            assert agent_record.result is not None
            assert hasattr(agent_record.result, "success")
            assert hasattr(agent_record.result, "message")

    def test_tick_increments_day(self, config):
        """Day counter increments after ticks_per_day ticks."""
        config.ticks_per_day = 10
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        for _ in range(10):
            engine.step_all()

        assert engine.state.day == 1

    def test_time_of_day_progression(self, config):
        """Time of day changes based on tick."""
        config.ticks_per_day = 24
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        # Tick to hour 6 (dawn: 5-7)
        for _ in range(6):
            engine.step_all()
        assert engine.get_time_of_day() == "dawn"

        # Tick to hour 10 (day: 8-16)
        for _ in range(4):
            engine.step_all()
        assert engine.get_time_of_day() == "day"


class TestBackwardCompatStep:
    """Test legacy single-agent step() method (deprecated)."""

    def test_step_single_action(self, engine):
        """step() executes single action for legacy agent (deprecated)."""
        engine.setup_legacy_mode()  # Using deprecated method intentionally for testing
        agent = engine.agent
        initial_x = agent.x

        action = Action(type=ActionType.MOVE, direction=Direction.EAST)
        record = engine.step(action)

        assert record.action.type == ActionType.MOVE
        assert agent.x == initial_x + 1

    def test_step_applies_needs_decay(self, engine):
        """step() applies needs decay (deprecated)."""
        engine.setup_legacy_mode()  # Using deprecated method intentionally for testing
        agent = engine.agent
        initial_hunger = agent.needs.hunger

        engine.step(Action(type=ActionType.WAIT))

        assert agent.needs.hunger < initial_hunger

    def test_step_increments_tick(self, engine):
        """step() increments tick counter (deprecated)."""
        engine.setup_legacy_mode()  # Using deprecated method intentionally for testing
        initial_tick = engine.state.tick

        engine.step(Action(type=ActionType.WAIT))

        assert engine.state.tick == initial_tick + 1
