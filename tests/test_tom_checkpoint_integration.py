"""Integration test: ToM mental models persist across checkpoint save/load."""

import tempfile
from pathlib import Path

from cogniarch.config import SimulationConfig
from cogniarch.persistence.checkpoint import CheckpointManager
from cogniarch.simulation.engine import SimulationEngine


def test_tom_mental_models_persist_across_checkpoint():
    """Verify ToM mental models are fully restored from checkpoint.

    This is the critical test for Fix 1: ensures that learned social knowledge
    (agent models in MindState) is not erased on checkpoint restore.
    """
    # Create engine (ToM is enabled by default via rewire_subsystems)
    config = SimulationConfig(
        seed=42,
        world_width=64,
        world_height=64,
        num_agents=3,
        max_ticks=20,
    )

    engine1 = SimulationEngine(config)
    engine1.setup_multi_agent()

    # Run for a few ticks to let agents build mental models
    for _ in range(10):
        engine1.step_all()

    # Collect ToM state before checkpoint
    tom_state_before = {}
    for agent in engine1.registry.living_agents():
        loop = engine1.registry.get_awareness_loop(agent.agent_id)
        if loop:
            strategy = loop.strategy
            # Walk wrapper chain to find TheoryOfMindStrategy
            for _ in range(5):
                if hasattr(strategy, "mind_state"):
                    tom_state_before[str(agent.agent_id)] = {
                        "owner_id": strategy.mind_state.owner_id,
                        "model_count": len(strategy.mind_state.models),
                        "known_agents": set(strategy.mind_state.known_agents()),
                    }
                    # Sample a model if available
                    if strategy.mind_state.models:
                        sample_id = list(strategy.mind_state.models.keys())[0]
                        sample_model = strategy.mind_state.models[sample_id]
                        tom_state_before[str(agent.agent_id)]["sample_model"] = {
                            "agent_id": sample_model.agent_id,
                            "estimated_disposition": sample_model.estimated_disposition,
                            "ticks_observed": sample_model.ticks_observed,
                            "times_helped_me": sample_model.times_helped_me,
                            "times_attacked_me": sample_model.times_attacked_me,
                        }
                    break
                if hasattr(strategy, "inner_strategy"):
                    strategy = strategy.inner_strategy
                elif hasattr(strategy, "_inner"):
                    strategy = strategy._inner
                else:
                    break

    # Save checkpoint
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)
        filepath = manager.save(engine1)

        # Load from checkpoint
        engine2 = manager.load(filepath)
        assert engine2 is not None

        # Verify ToM state restored
        for agent in engine2.registry.living_agents():
            agent_id_str = str(agent.agent_id)
            if agent_id_str not in tom_state_before:
                continue

            loop = engine2.registry.get_awareness_loop(agent.agent_id)
            assert loop is not None

            strategy = loop.strategy
            mind_state = None
            for _ in range(5):
                if hasattr(strategy, "mind_state"):
                    mind_state = strategy.mind_state
                    break
                if hasattr(strategy, "inner_strategy"):
                    strategy = strategy.inner_strategy
                elif hasattr(strategy, "_inner"):
                    strategy = strategy._inner
                else:
                    break

            assert mind_state is not None, f"No MindState found for {agent_id_str}"

            expected = tom_state_before[agent_id_str]
            assert mind_state.owner_id == expected["owner_id"]
            assert len(mind_state.models) == expected["model_count"]
            assert set(mind_state.known_agents()) == expected["known_agents"]

            # Verify sample model details if available
            if "sample_model" in expected and mind_state.models:
                sample_id = list(mind_state.models.keys())[0]
                restored_model = mind_state.models[sample_id]
                expected_model = expected["sample_model"]

                assert restored_model.agent_id == expected_model["agent_id"]
                assert restored_model.estimated_disposition == expected_model["estimated_disposition"]
                assert restored_model.ticks_observed == expected_model["ticks_observed"]
                assert restored_model.times_helped_me == expected_model["times_helped_me"]
                assert restored_model.times_attacked_me == expected_model["times_attacked_me"]


def test_effectiveness_engine_fitness_snapshots_persist():
    """Verify effectiveness engine fitness snapshots are restored from checkpoint."""
    config = SimulationConfig(
        seed=123,
        world_width=64,
        world_height=64,
        num_agents=2,
        max_ticks=30,
    )

    engine1 = SimulationEngine(config)
    engine1.setup_multi_agent()

    # Run simulation to build fitness snapshots
    for _ in range(20):
        engine1.step_all()

    # Capture fitness snapshot state before checkpoint
    fitness_snapshots_before = {}
    if hasattr(engine1, "effectiveness_engine") and engine1.effectiveness_engine:
        for agent_id, snapshots in engine1.effectiveness_engine._fitness_snapshots.items():
            fitness_snapshots_before[agent_id] = list(snapshots)

    # Save and load checkpoint
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(checkpoint_dir=tmpdir)
        filepath = manager.save(engine1)
        engine2 = manager.load(filepath)

        assert engine2 is not None

        # Verify fitness snapshots restored
        if hasattr(engine2, "effectiveness_engine") and engine2.effectiveness_engine:
            for agent_id, expected_snapshots in fitness_snapshots_before.items():
                restored_snapshots = engine2.effectiveness_engine._fitness_snapshots.get(agent_id, [])
                assert len(restored_snapshots) == len(expected_snapshots)
                # Compare snapshots (tick, fitness)
                for (tick1, fitness1), (tick2, fitness2) in zip(expected_snapshots, restored_snapshots):
                    assert tick1 == tick2
                    assert abs(fitness1 - fitness2) < 1e-9


def test_trajectory_records_effectiveness_data():
    """Verify trajectory recorder captures effectiveness scoring data."""
    from cogniarch.trajectory.recorder import TrajectoryRecorder

    config = SimulationConfig(
        seed=456,
        world_width=64,
        world_height=64,
        num_agents=1,
        max_ticks=10,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    with tempfile.TemporaryDirectory() as tmpdir:
        recorder = TrajectoryRecorder(output_dir=tmpdir)
        recorder.start_run(engine)

        # Run a few ticks
        for _ in range(5):
            tick_record = engine.step_all()
            recorder.record_tick(engine, tick_record)

        recorder.end_run(engine)

        # Verify snapshots have effectiveness fields
        dataset = recorder.get_dataset()
        assert len(dataset.agent_snapshots) > 0

        for snapshot in dataset.agent_snapshots:
            # Check that new fields exist
            assert hasattr(snapshot, "effectiveness_classifier_accuracy")
            assert hasattr(snapshot, "effectiveness_router_quality")
            assert hasattr(snapshot, "metacog_fok_confidence")

            # Check that they have sensible default values
            assert 0.0 <= snapshot.effectiveness_classifier_accuracy <= 1.0
            assert isinstance(snapshot.effectiveness_router_quality, dict)
            assert 0.0 <= snapshot.metacog_fok_confidence <= 1.0
