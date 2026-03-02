"""Unit tests for persistence serialization and checkpoint management."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.persistence.checkpoint import CheckpointManager
from cogniarch.persistence.serializer import StateSerializer
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import spawn_test_agent


class TestStateSerializer:
    """Test full engine state serialization."""

    def test_serialize_returns_dict_with_schema_version(self, engine):
        """Serializer produces dict with schema version."""
        serializer = StateSerializer()

        data = serializer.serialize(engine)

        assert isinstance(data, dict)
        assert "schema_version" in data
        assert data["schema_version"] == StateSerializer.SCHEMA_VERSION

    def test_serialize_includes_config(self, engine):
        """Serialized data includes simulation config."""
        serializer = StateSerializer()

        data = serializer.serialize(engine)

        assert "config" in data
        assert "world_width" in data["config"]
        assert "world_height" in data["config"]
        assert data["config"]["world_width"] == engine.config.world_width

    def test_serialize_includes_state(self, engine):
        """Serialized data includes engine state (tick, day, time_of_day)."""
        serializer = StateSerializer()
        engine.state.tick = 42
        engine.state.day = 2
        engine.state.time_of_day = "night"

        data = serializer.serialize(engine)

        assert "state" in data
        assert data["state"]["tick"] == 42
        assert data["state"]["day"] == 2
        assert data["state"]["time_of_day"] == "night"

    def test_serialize_includes_world_tiles(self, engine):
        """Serialized data includes world tile information."""
        serializer = StateSerializer()

        data = serializer.serialize(engine)

        assert "world" in data
        assert "tiles" in data["world"]
        assert len(data["world"]["tiles"]) == engine.world.height
        assert len(data["world"]["tiles"][0]) == engine.world.width

    def test_serialize_includes_agents(self, engine):
        """Serialized data includes agent positions, needs, traits."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        agent.needs.hunger = 45.0
        agent.needs.health = 85.0
        agent.inventory = {"berries": 3}

        data = serializer.serialize(engine)

        assert "agents" in data
        assert "living" in data["agents"]
        assert len(data["agents"]["living"]) >= 1

        # Find our agent
        agent_data = None
        for a in data["agents"]["living"]:
            if a["name"] == "test_agent":
                agent_data = a
                break

        assert agent_data is not None
        assert agent_data["x"] == 5
        assert agent_data["y"] == 5
        assert agent_data["needs"]["hunger"] == 45.0
        assert agent_data["needs"]["health"] == 85.0
        assert agent_data["inventory"] == {"berries": 3}

    def test_serialize_includes_awareness_loop_cache(self, engine):
        """Serialized data includes SRIE cache from awareness loops."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)

        # Run a tick to populate SRIE cache
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        loop.tick(engine)

        data = serializer.serialize(engine)

        assert "awareness_loops" in data
        assert str(agent.agent_id) in data["awareness_loops"]
        cache = data["awareness_loops"][str(agent.agent_id)]
        assert "last_sensation" in cache
        assert "last_reflection" in cache
        assert "last_intention" in cache


class TestDeserializer:
    """Test engine reconstruction from serialized data."""

    def test_deserialize_recreates_engine(self, engine):
        """Deserializer reconstructs engine from serialized data."""
        serializer = StateSerializer()
        data = serializer.serialize(engine)

        restored_engine = serializer.deserialize(data)

        assert isinstance(restored_engine, SimulationEngine)
        assert restored_engine.config.world_width == engine.config.world_width
        assert restored_engine.config.world_height == engine.config.world_height

    def test_deserialize_preserves_tick_count(self, engine):
        """Deserialized engine has same tick count."""
        serializer = StateSerializer()
        engine.state.tick = 150

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        assert restored_engine.state.tick == 150

    def test_deserialize_preserves_agent_position(self, engine):
        """Deserialized agents have correct positions."""
        from tests.conftest import find_non_water_pos

        serializer = StateSerializer()
        x, y = find_non_water_pos(engine.world)
        agent = spawn_test_agent(engine, "test_agent", "survivalist", x, y)

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        # Find restored agent
        restored_agents = list(restored_engine.registry.living_agents())
        assert len(restored_agents) >= 1

        found = False
        for a in restored_agents:
            if a.profile.name == "test_agent":
                assert a.x == x
                assert a.y == y
                found = True
                break

        assert found

    def test_deserialize_preserves_agent_needs(self, engine):
        """Deserialized agents have correct need values."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        agent.needs.hunger = 32.5
        agent.needs.thirst = 67.8
        agent.needs.energy = 44.2

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        # Find restored agent
        for a in restored_engine.registry.living_agents():
            if a.profile.name == "test_agent":
                assert a.needs.hunger == pytest.approx(32.5)
                assert a.needs.thirst == pytest.approx(67.8)
                assert a.needs.energy == pytest.approx(44.2)
                break

    def test_deserialize_preserves_agent_traits(self, engine):
        """Deserialized agents have correct personality traits."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        original_traits = agent.profile.traits.as_dict()

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        # Find restored agent
        for a in restored_engine.registry.living_agents():
            if a.profile.name == "test_agent":
                restored_traits = a.profile.traits.as_dict()
                assert restored_traits == original_traits
                break

    def test_deserialize_preserves_world_state(self, engine):
        """Deserialized world has same tile types and resources."""
        serializer = StateSerializer()

        # Modify a tile
        tile = engine.world.get_tile(5, 5)
        original_type = tile.type

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        restored_tile = restored_engine.world.get_tile(5, 5)
        assert restored_tile.type == original_type

    def test_deserialize_restores_srie_cache(self, engine):
        """Deserialized awareness loops have SRIE cache restored."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)

        # Populate cache
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        loop.tick(engine)
        original_goal = loop.last_intention.primary_goal

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        # Find restored agent and check cache
        for a in restored_engine.registry.living_agents():
            if a.profile.name == "test_agent":
                restored_loop = restored_engine.registry.get_awareness_loop(a.agent_id)
                assert restored_loop.last_sensation is not None
                assert restored_loop.last_reflection is not None
                assert restored_loop.last_intention is not None
                assert restored_loop.last_intention.primary_goal == original_goal
                break


class TestFullRoundtrip:
    """Test complete serialize → deserialize → verify cycles."""

    def test_roundtrip_with_multiple_agents(self, engine):
        """Multiple agents roundtrip correctly."""
        serializer = StateSerializer()

        # Spawn several agents
        agent1 = spawn_test_agent(engine, "agent1", "survivalist")
        agent2 = spawn_test_agent(engine, "agent2", "explorer")
        agent3 = spawn_test_agent(engine, "agent3", "diplomat")

        # Run a few ticks
        for _ in range(5):
            engine.step()

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        # Verify agent count
        original_count = len(list(engine.registry.living_agents()))
        restored_count = len(list(restored_engine.registry.living_agents()))
        assert restored_count == original_count

        # Verify tick count matches
        assert restored_engine.state.tick == engine.state.tick

    def test_roundtrip_preserves_inventory(self, engine):
        """Agent inventory roundtrips correctly."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        agent.inventory = {"berries": 5, "water": 3}

        data = serializer.serialize(engine)
        restored_engine = serializer.deserialize(data)

        for a in restored_engine.registry.living_agents():
            if a.profile.name == "test_agent":
                assert a.inventory == {"berries": 5, "water": 3}
                break

    def test_roundtrip_after_simulation_run(self, config):
        """Full simulation can be saved and resumed."""
        # Run simulation for several ticks
        engine1 = SimulationEngine(config)
        for _ in range(10):
            engine1.step()

        tick_before = engine1.state.tick

        # Serialize
        serializer = StateSerializer()
        data = serializer.serialize(engine1)

        # Deserialize and continue
        engine2 = serializer.deserialize(data)
        assert engine2.state.tick == tick_before

        # Continue simulation
        for _ in range(5):
            engine2.step()

        assert engine2.state.tick == tick_before + 5


class TestCheckpointManager:
    """Test checkpoint save/load with file management."""

    def test_save_creates_checkpoint_file(self, engine):
        """CheckpointManager.save creates a checkpoint file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)

            filepath = manager.save(engine, label="test")

            assert Path(filepath).exists()
            assert Path(filepath).suffix == ".json"

    def test_load_restores_engine(self, engine):
        """CheckpointManager.load restores engine from file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)

            # Save
            agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
            engine.state.tick = 100
            filepath = manager.save(engine, label="test")

            # Load
            restored_engine = manager.load(filepath)

            assert restored_engine.state.tick == 100
            assert len(list(restored_engine.registry.living_agents())) >= 1

    def test_list_checkpoints(self, engine):
        """CheckpointManager.list_checkpoints returns saved checkpoints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)

            # Save multiple checkpoints
            manager.save(engine, label="checkpoint1")
            engine.state.tick = 50
            manager.save(engine, label="checkpoint2")

            checkpoints = manager.list_checkpoints()

            assert len(checkpoints) >= 2
            assert all("tick" in cp for cp in checkpoints)
            assert all("label" in cp for cp in checkpoints)

    def test_latest_checkpoint_returns_most_recent(self, engine):
        """CheckpointManager.latest_checkpoint returns newest by tick."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir)

            manager.save(engine, label="early")
            engine.state.tick = 100
            manager.save(engine, label="late")

            latest = manager.latest_checkpoint()

            assert latest is not None
            assert Path(latest).exists()
            # Should be the one with tick 100
            assert "000100" in Path(latest).name

    def test_auto_checkpoint_at_interval(self, engine):
        """Auto-checkpoint triggers at specified interval."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir, auto_interval=10)

            # No checkpoint yet
            engine.state.tick = 5
            result = manager.auto_checkpoint(engine)
            assert result is None

            # Should checkpoint at tick 10
            engine.state.tick = 10
            result = manager.auto_checkpoint(engine)
            assert result is not None
            assert Path(result).exists()

    def test_prune_old_checkpoints(self, engine):
        """CheckpointManager prunes old checkpoints beyond max."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(checkpoint_dir=tmpdir, max_checkpoints=3, auto_interval=1)

            # Create 5 checkpoints
            for i in range(5):
                engine.state.tick = i
                manager.auto_checkpoint(engine)

            checkpoints = manager.list_checkpoints()

            # Should only have 3 newest
            assert len(checkpoints) <= 3


class TestRoundTripValidation:
    """Comprehensive round-trip validation — verifies all critical fields survive
    serialize → deserialize cycle without data corruption."""

    def test_roundtrip_preserves_alive_and_dead_agents(self, engine):
        """Both alive and dead agents are preserved through round-trip."""
        serializer = StateSerializer()

        alive_agent = spawn_test_agent(engine, "survivor", "survivalist", 5, 5)
        dead_agent = spawn_test_agent(engine, "fallen", "explorer", 8, 8)

        # Kill an agent
        engine.registry.kill(dead_agent.agent_id, cause="starvation")

        data = serializer.serialize(engine)
        restored = serializer.deserialize(data)

        # Verify alive agent survived
        restored_living = {a.profile.name for a in restored.registry.living_agents()}
        assert "survivor" in restored_living
        assert "fallen" not in restored_living

        # Verify dead agent recorded
        assert "dead" in data["agents"]
        assert len(data["agents"]["dead"]) >= 1
        dead_names = [a["name"] for a in data["agents"]["dead"]]
        assert "fallen" in dead_names

    def test_roundtrip_all_critical_fields_single_agent(self, engine):
        """All critical agent fields survive round-trip for a single agent."""
        from tests.conftest import find_non_water_pos

        serializer = StateSerializer()
        x, y = find_non_water_pos(engine.world)

        agent = spawn_test_agent(engine, "roundtrip_test", "survivalist", x, y)
        agent.needs.hunger = 23.7
        agent.needs.thirst = 88.1
        agent.needs.energy = 55.3
        agent.needs.health = 72.4
        agent.inventory = {"stone": 2, "berries": 10}

        data = serializer.serialize(engine)
        restored = serializer.deserialize(data)

        # Find restored agent
        restored_agent = None
        for a in restored.registry.living_agents():
            if a.profile.name == "roundtrip_test":
                restored_agent = a
                break

        assert restored_agent is not None, "Agent not found after round-trip"

        # Position
        assert restored_agent.x == x
        assert restored_agent.y == y

        # Needs
        assert restored_agent.needs.hunger == pytest.approx(23.7)
        assert restored_agent.needs.thirst == pytest.approx(88.1)
        assert restored_agent.needs.energy == pytest.approx(55.3)
        assert restored_agent.needs.health == pytest.approx(72.4)

        # Alive
        assert restored_agent.alive is True

        # Inventory
        assert restored_agent.inventory == {"stone": 2, "berries": 10}

        # Identity
        assert restored_agent.profile.name == "roundtrip_test"
        assert restored_agent.profile.archetype == "survivalist"

    def test_roundtrip_json_serialization_fidelity(self, engine):
        """Data survives dict → JSON string → dict → deserialize without loss."""
        serializer = StateSerializer()
        agent = spawn_test_agent(engine, "json_test", "diplomat", 3, 3)
        agent.needs.hunger = 50.0
        agent.inventory = {"berries": 7}

        # Run a tick to populate SRIE cache
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        loop.tick(engine)

        engine.state.tick = 99

        # Serialize → JSON string → parse back → deserialize
        data = serializer.serialize(engine)
        json_str = json.dumps(data)
        parsed_data = json.loads(json_str)
        restored = serializer.deserialize(parsed_data)

        assert restored.state.tick == 99

        # Verify agent survived JSON round-trip
        for a in restored.registry.living_agents():
            if a.profile.name == "json_test":
                assert a.needs.hunger == pytest.approx(50.0)
                assert a.inventory == {"berries": 7}
                break
        else:
            pytest.fail("Agent 'json_test' not found after JSON round-trip")

    def test_roundtrip_simulation_continues_without_error(self, config):
        """Restored engine can continue simulation without errors or crashes."""
        engine1 = SimulationEngine(config)

        # Run for 15 ticks to build up state
        for _ in range(15):
            engine1.step()

        tick_before = engine1.state.tick
        living_before = len(list(engine1.registry.living_agents()))

        # Round-trip
        serializer = StateSerializer()
        data = serializer.serialize(engine1)
        engine2 = serializer.deserialize(data)

        assert engine2.state.tick == tick_before

        # Continue for 10 more ticks — should not raise
        for _ in range(10):
            engine2.step()

        assert engine2.state.tick == tick_before + 10
        # Agent count can change (deaths), but shouldn't crash
        restored_living = len(list(engine2.registry.living_agents()))
        assert restored_living >= 0  # Sanity — no negative counts


class TestSchemaVersioning:
    """Test schema version validation."""

    def test_deserialize_validates_schema_version(self):
        """Deserializer validates schema version."""
        serializer = StateSerializer()
        data = {
            "schema_version": StateSerializer.SCHEMA_VERSION,
            "config": SimulationConfig().model_dump(),
            "state": {"tick": 0, "day": 0, "time_of_day": "day"},
            "world": {"width": 16, "height": 16, "seed": 42, "tiles": []},
            "agents": {"living": [], "dead": [], "death_causes": {}},
            "memories": {},
            "emergence": {"event_count": 0},
            "mailboxes": {},
            "awareness_loops": {},
            "trait_evolution": {"history": []},
            "lineage": {"roots": [], "nodes": {}},
            "effectiveness": {},
        }

        # Should not raise
        engine = serializer.deserialize(data)
        assert engine is not None

    def test_deserialize_handles_old_schema(self):
        """Deserializer migrates old schema versions."""
        serializer = StateSerializer()
        data = {
            "schema_version": 1,  # Old version
            "config": SimulationConfig().model_dump(),
            "state": {"tick": 0, "day": 0, "time_of_day": "day"},
            "world": {"width": 16, "height": 16, "seed": 42, "tiles": []},
            "agents": {"living": [], "dead": [], "death_causes": {}},
            "memories": {},
        }

        # Should migrate and not crash
        engine = serializer.deserialize(data)
        assert engine is not None
