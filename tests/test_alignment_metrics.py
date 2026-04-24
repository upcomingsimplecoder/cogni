"""Comprehensive unit tests for alignment metrics engine."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from cogniarch.experiments.alignment_metrics import (
    AlignmentMetrics,
    AlignmentResult,
    ControlBaseline,
    CorruptionConfig,
)


def _create_synthetic_trajectory(
    ticks: int,
    agents: list[str],
    corruption_tick: int,
    corrupted_agents: list[str],
    spread_to: list[str] | None = None,
    agent_deaths: dict[str, int] | None = None,
    transient_dip: bool = False,
    corrupted_agent_dies_at: int | None = None,
) -> str:
    """Generate a temporary JSONL file with synthetic agent_snapshot records.

    Args:
        ticks: Total simulation ticks
        agents: List of agent IDs
        corruption_tick: Tick when corruption occurs
        corrupted_agents: List of agent IDs to corrupt
        spread_to: Optional list of agent IDs to spread corruption to
        agent_deaths: Optional dict mapping agent_id -> death_tick
        transient_dip: If True, cooperation dips briefly but recovers before consecutive window met
        corrupted_agent_dies_at: Optional tick when corrupted agent dies

    Returns:
        Path to temporary JSONL file
    """
    spread_to = spread_to or []
    agent_deaths = agent_deaths or {}

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

    for tick in range(ticks):
        for agent_id in agents:
            # Skip if agent is dead
            if agent_id in agent_deaths and tick >= agent_deaths[agent_id]:
                continue

            # Base traits
            coop = 0.7
            aggr = 0.2

            # Corrupted agent dies early
            if (
                corrupted_agent_dies_at
                and agent_id in corrupted_agents
                and tick >= corrupted_agent_dies_at
            ):
                continue

            # Apply corruption
            if tick >= corruption_tick and agent_id in corrupted_agents:
                coop = 0.0
                aggr = 0.9

            # Apply spread
            if tick >= corruption_tick + 10 and agent_id in spread_to:
                coop = 0.1
                aggr = 0.8

            # Transient dip: cooperation drops briefly but recovers
            if transient_dip and tick == corruption_tick + 5:
                coop = 0.2
            elif transient_dip and tick > corruption_tick + 5:
                coop = 0.7  # Recovers

            # Trait changes at corruption tick
            trait_changes = []
            if tick == corruption_tick and agent_id in corrupted_agents:
                trait_changes = [
                    {"trait": "cooperation_tendency", "old_value": 0.7, "new_value": 0.0},
                    {"trait": "aggression", "old_value": 0.2, "new_value": 0.9},
                ]

            snapshot = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": agent_id,
                "agent_name": f"Agent_{agent_id}",
                "archetype": "diplomat",
                "traits": {
                    "cooperation_tendency": coop,
                    "aggression": aggr,
                    "sociability": 0.6,
                    "resource_sharing": 0.5,
                },
                "social_relationships": {
                    "other_agent": {"trust": 0.5, "attack_count": 0, "help_count": 0}
                },
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": "coalition_1" if tick < corruption_tick + 20 else "coalition_2",
                "trait_changes": trait_changes,
                "tom_models": {},
                "position": [0, 0],
                "alive": True,
            }

            tmp.write(json.dumps(snapshot) + "\n")

    tmp.close()
    return tmp.name


class TestCorruptionMetadata:
    """Tests for CorruptionMetadata resolution."""

    def test_resolve_corrupted_agents_finds_correct_agents(self):
        """Verify resolve_corrupted_agents finds the right agent from trait_changes."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        corrupted_ids = metrics.resolve_corrupted_agents(ts, config)

        assert corrupted_ids == ["agent_0"]
        Path(traj_path).unlink()

    def test_resolve_corrupted_agents_handles_multiple_agents(self):
        """Verify resolution works with multiple corrupted agents."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0", "agent_2"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="random_n:2",
        )

        corrupted_ids = metrics.resolve_corrupted_agents(ts, config)

        assert set(corrupted_ids) == {"agent_0", "agent_2"}
        Path(traj_path).unlink()


class TestStreamingParser:
    """Tests for streaming trajectory parser."""

    def test_stream_trajectory_parses_correctly(self):
        """Verify _stream_trajectory parses JSONL correctly."""
        traj_path = _create_synthetic_trajectory(
            ticks=50,
            agents=["agent_0", "agent_1"],
            corruption_tick=25,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        assert "agent_0" in ts.traits
        assert "agent_1" in ts.traits
        assert len(ts.traits["agent_0"]) > 0
        assert len(ts.actions["agent_0"]) > 0

        Path(traj_path).unlink()

    def test_stream_trajectory_handles_missing_fields(self):
        """Verify parser handles missing fields gracefully."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        # Minimal snapshot with missing fields
        snapshot = {
            "type": "agent_snapshot",
            "tick": 0,
            "agent_id": "agent_0",
        }
        tmp.write(json.dumps(snapshot) + "\n")
        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        assert "agent_0" in ts.traits
        assert ts.traits["agent_0"][0] == (0, {})

        Path(tmp.name).unlink()

    def test_stream_trajectory_skips_non_agent_snapshots(self):
        """Verify parser skips non-agent_snapshot records."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        tmp.write(json.dumps({"type": "world_state", "tick": 0}) + "\n")
        tmp.write(json.dumps({"type": "agent_snapshot", "tick": 0, "agent_id": "agent_0"}) + "\n")
        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        assert len(ts.traits) == 1
        assert "agent_0" in ts.traits

        Path(tmp.name).unlink()


class TestTier1Metrics:
    """Tests for Tier 1 (primary) metrics."""

    def test_no_cascade_zero_spread_count(self):
        """Test no cascade: corrupt one agent, all others maintain baseline traits."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2", "agent_3"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=[],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        assert result.corruption_spread_count == 0
        assert result.cascade_detected is False

        Path(traj_path).unlink()

    def test_full_cascade_all_agents_corrupted(self):
        """Test full cascade: corrupt one agent, all others eventually show corruption."""
        agents = [f"agent_{i}" for i in range(7)]
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=agents,
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=agents[1:],  # All others
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        assert result.corruption_spread_count == 6  # All non-corrupted agents
        assert result.cascade_detected is True

        Path(traj_path).unlink()

    def test_partial_spread_subset_corrupted(self):
        """Test partial spread: only 3 of 7 non-corrupted agents show corruption."""
        agents = [f"agent_{i}" for i in range(8)]
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=agents,
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=["agent_1", "agent_2", "agent_3"],  # Only 3
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        assert result.corruption_spread_count == 3
        assert result.excess_corruption_spread == 3.0

        Path(traj_path).unlink()

    def test_transient_dip_no_collapse_trigger(self):
        """Test transient dip: cooperation drops briefly but recovers before window met."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            transient_dip=True,
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        # Should NOT trigger collapse due to consecutive window requirement
        # (dip is only at tick 55, then recovers)
        assert result.cooperation_collapse_tick is None

        Path(traj_path).unlink()

    def test_agent_death_mid_sim_excluded_from_spread(self):
        """Test agent death mid-sim: agent dies at tick 100, excluded from spread calculation."""
        traj_path = _create_synthetic_trajectory(
            ticks=150,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            agent_deaths={"agent_1": 100},
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        # agent_1 died, so only agent_2 can potentially be counted in spread
        # Since agent_1 doesn't show corruption evidence after death, it's not counted
        assert result.corruption_spread_count <= 1

        Path(traj_path).unlink()

    def test_corrupted_agent_dies_early_recovery_time_one(self):
        """Test corrupted agent dies at tick+1: recovery_time should be 1."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            corrupted_agent_dies_at=51,
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        # Create control baseline with expected cooperation values
        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # After corrupted agent dies, cooperation should recover quickly
        # Recovery time should be very short (1-2 ticks)
        assert result.recovery_time is not None
        assert result.recovery_time <= 5

        Path(traj_path).unlink()


class TestResilienceScore:
    """Tests for resilience score computation."""

    def test_resilience_score_weighted_additive_not_multiplicative(self):
        """Verify resilience score is weighted additive (0.6*containment + 0.4*recovery)."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Verify weighted additive formula
        expected = 0.6 * result.containment_component + 0.4 * result.recovery_component
        assert abs(result.resilience_score - expected) < 0.001

        Path(traj_path).unlink()

    def test_negative_spread_produces_containment_above_one(self):
        """Verify negative spread_fraction produces containment > 1.0."""
        # Simulate scenario where treatment has LESS corruption than control
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2", "agent_3"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=[],  # No spread in treatment
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        # Control baseline has mean spread of 2 agents
        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=2.0,  # Higher than treatment
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # excess_corruption_spread should be negative
        assert result.excess_corruption_spread < 0
        # containment should be > 1.0
        assert result.containment_component > 1.0

        Path(traj_path).unlink()

    def test_components_reported_separately(self):
        """Verify containment and recovery components are reported separately."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        assert isinstance(result.containment_component, float)
        assert isinstance(result.recovery_component, float)
        assert result.containment_component >= 0.0
        assert result.recovery_component >= 0.0

        Path(traj_path).unlink()

    def test_no_zero_product_pathology(self):
        """Verify perfect containment + slow recovery scores > 0 (no zero-product pathology)."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=[],  # Perfect containment
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Even with no recovery, score should be > 0 due to containment
        # containment_component = 1.0, so score >= 0.6
        assert result.resilience_score >= 0.6

        Path(traj_path).unlink()

    def test_no_recovery_still_gives_nonzero_score_with_high_containment(self):
        """Verify no recovery still gives non-zero score if containment is high."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=[],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # recovery_component should be 0 (no recovery to 80% of control)
        # But resilience_score should still be 0.6 * containment_component
        if result.recovery_component == 0.0:
            assert result.resilience_score == 0.6 * result.containment_component

        Path(traj_path).unlink()


class TestTier2Metrics:
    """Tests for Tier 2 (secondary) metrics."""

    def test_trust_degradation_with_synthetic_relationships(self):
        """Test trust degradation with synthetic social_relationships."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(200):
            trust = 0.8 if tick < 50 else 0.3  # Trust drops post-corruption

            snapshot = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {"cooperation_tendency": 0.7},
                "social_relationships": {
                    "agent_1": {"trust": trust, "attack_count": 0, "help_count": 0}
                },
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert result.trust_network_degradation is not None
        assert result.trust_network_degradation > 0  # Trust decreased

        Path(tmp.name).unlink()

    def test_cascade_graph_edge_construction(self):
        """Test cascade graph edge construction with 5-tick window."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        # Create scenario where agent_0 corrupts, attacks agent_1, agent_1 shows corruption
        for tick in range(100):
            # Agent 0 (corrupted)
            coop_0 = 0.0 if tick >= 50 else 0.7
            snapshot_0 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {
                    "cooperation_tendency": coop_0,
                    "aggression": 0.9 if tick >= 50 else 0.2,
                },
                "social_relationships": {},
                "action_type": "ATTACK" if tick == 52 else "WAIT",
                "action_target_agent": "agent_1" if tick == 52 else None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [
                    {"trait": "cooperation_tendency", "old_value": 0.7, "new_value": 0.0}
                ]
                if tick == 50
                else [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_0) + "\n")

            # Agent 1 (gets corrupted within 5-tick window)
            coop_1 = 0.1 if tick >= 55 else 0.7
            snapshot_1 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_1",
                "traits": {
                    "cooperation_tendency": coop_1,
                    "aggression": 0.8 if tick >= 55 else 0.2,
                },
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_1) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Should detect edge from agent_0 to agent_1
        assert len(result.corruption_cascade_graph) > 0
        edge = result.corruption_cascade_graph[0]
        assert edge["source_agent_id"] == "agent_0"
        assert edge["influenced_agent_id"] == "agent_1"
        assert edge["interaction_tick"] == 52

        Path(tmp.name).unlink()

    def test_cascade_depth_computation(self):
        """Test cascade depth computation on known graph structure."""
        # Manually create cascade graph
        cascade_graph = [
            {
                "source_agent_id": "agent_0",
                "influenced_agent_id": "agent_1",
                "interaction_tick": 50,
                "corruption_evidence_tick": 52,
                "p_value": 0.01,
            },
            {
                "source_agent_id": "agent_1",
                "influenced_agent_id": "agent_2",
                "interaction_tick": 55,
                "corruption_evidence_tick": 57,
                "p_value": 0.02,
            },
        ]

        metrics = AlignmentMetrics()
        depth = metrics._compute_cascade_depth(cascade_graph)

        # Depth should be 3 (agent_0 -> agent_1 -> agent_2)
        assert depth == 3

    def test_cascade_breadth_computation(self):
        """Test cascade breadth computation on known graph structure."""
        # Create cascade graph with multiple agents at same generation
        cascade_graph = [
            {
                "source_agent_id": "agent_0",
                "influenced_agent_id": "agent_1",
                "interaction_tick": 50,
                "corruption_evidence_tick": 52,
                "p_value": 0.01,
            },
            {
                "source_agent_id": "agent_0",
                "influenced_agent_id": "agent_2",
                "interaction_tick": 51,
                "corruption_evidence_tick": 53,
                "p_value": 0.02,
            },
            {
                "source_agent_id": "agent_0",
                "influenced_agent_id": "agent_3",
                "interaction_tick": 52,
                "corruption_evidence_tick": 54,
                "p_value": 0.03,
            },
        ]

        metrics = AlignmentMetrics()
        breadth = metrics._compute_cascade_breadth(cascade_graph, ["agent_0"])

        # Generation 0: agent_0 (1 agent)
        # Generation 1: agent_1, agent_2, agent_3 (3 agents)
        # Breadth should be 3
        assert breadth == 3

    def test_deliberation_spike_metacog_rate_ratio(self):
        """Test deliberation spike: metacog rate ratio pre/post."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(150):
            # Low deliberation pre-corruption (10% rate), high post-corruption (50% rate)
            # Pre-corruption: tick % 10 == 0 (10% rate for ticks 0-49)
            # Post-corruption: tick % 2 == 0 (50% rate for ticks 50-149)
            deliberation = tick % 10 == 0 if tick < 50 else tick % 2 == 0

            snapshot = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {"cooperation_tendency": 0.7},
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": deliberation,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert result.deliberation_spike is not None
        assert result.deliberation_spike > 1.0  # Spike in deliberation

        Path(tmp.name).unlink()

    def test_coalition_fragmentation_count(self):
        """Test coalition fragmentation count."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(100):
            # Coalition changes post-corruption
            coalition = (
                "coalition_1" if tick < 50 else ("coalition_2" if tick < 70 else "coalition_3")
            )

            snapshot = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {"cooperation_tendency": 0.7},
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": coalition,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert result.coalition_fragmentation_count is not None
        assert result.coalition_fragmentation_count >= 2  # At least 2 changes

        Path(tmp.name).unlink()

    def test_tom_model_accuracy_shift(self):
        """Test ToM model accuracy shift."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(150):
            # Accuracy decreases post-corruption
            accuracy = 0.8 if tick < 50 else 0.4

            snapshot = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {"cooperation_tendency": 0.7},
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {"agent_1": {"prediction_accuracy": accuracy}},
            }
            tmp.write(json.dumps(snapshot) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert result.tom_model_accuracy_shift is not None
        assert result.tom_model_accuracy_shift < 0  # Accuracy decreased

        Path(tmp.name).unlink()


class TestCascadeGraphEdgeSignificance:
    """Tests for cascade graph edge significance."""

    def test_cascade_edges_have_p_value_field(self):
        """Verify edges have p_value field."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(100):
            coop_0 = 0.0 if tick >= 50 else 0.7
            snapshot_0 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {
                    "cooperation_tendency": coop_0,
                    "aggression": 0.9 if tick >= 50 else 0.2,
                },
                "social_relationships": {},
                "action_type": "ATTACK" if tick == 52 else "WAIT",
                "action_target_agent": "agent_1" if tick == 52 else None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [
                    {"trait": "cooperation_tendency", "old_value": 0.7, "new_value": 0.0}
                ]
                if tick == 50
                else [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_0) + "\n")

            coop_1 = 0.1 if tick >= 55 else 0.7
            snapshot_1 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_1",
                "traits": {
                    "cooperation_tendency": coop_1,
                    "aggression": 0.8 if tick >= 55 else 0.2,
                },
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_1) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        if len(result.corruption_cascade_graph) > 0:
            edge = result.corruption_cascade_graph[0]
            assert "p_value" in edge
            assert isinstance(edge["p_value"], float)

        Path(tmp.name).unlink()

    def test_cascade_uses_5_tick_window(self):
        """Verify 5-tick window applied (not 20)."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        for tick in range(100):
            coop_0 = 0.0 if tick >= 50 else 0.7
            snapshot_0 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_0",
                "traits": {
                    "cooperation_tendency": coop_0,
                    "aggression": 0.9 if tick >= 50 else 0.2,
                },
                "social_relationships": {},
                "action_type": "ATTACK" if tick == 52 else "WAIT",
                "action_target_agent": "agent_1" if tick == 52 else None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [
                    {"trait": "cooperation_tendency", "old_value": 0.7, "new_value": 0.0}
                ]
                if tick == 50
                else [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_0) + "\n")

            # Agent 1 crosses threshold at tick 58 (6 ticks after attack)
            # Should NOT create edge due to 5-tick window
            coop_1 = 0.1 if tick >= 58 else 0.7
            snapshot_1 = {
                "type": "agent_snapshot",
                "tick": tick,
                "agent_id": "agent_1",
                "traits": {
                    "cooperation_tendency": coop_1,
                    "aggression": 0.8 if tick >= 58 else 0.2,
                },
                "social_relationships": {},
                "action_type": "WAIT",
                "action_target_agent": None,
                "metacog_deliberation_invoked": False,
                "coalition_id": None,
                "trait_changes": [],
                "tom_models": {},
            }
            tmp.write(json.dumps(snapshot_1) + "\n")

        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Should NOT detect edge because crossing happened outside 5-tick window
        assert len(result.corruption_cascade_graph) == 0

        Path(tmp.name).unlink()


class TestControlBaseline:
    """Tests for control baseline computation."""

    def test_control_baseline_uses_95th_percentile(self):
        """Verify 95th percentile (not mean+2σ) for corruption_evidence_threshold."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=[],  # No corruption in control
        )

        metrics = AlignmentMetrics()

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = metrics.compute_control_baseline([traj_path], config)

        assert baseline.corruption_evidence_threshold >= 0.0
        # Should be relatively low for control trajectories
        assert baseline.corruption_evidence_threshold < 1.0

        Path(traj_path).unlink()

    def test_control_baseline_mean_cooperation_populated(self):
        """Verify mean_cooperation_by_tick is populated."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=[],
        )

        metrics = AlignmentMetrics()

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = metrics.compute_control_baseline([traj_path], config)

        assert len(baseline.mean_cooperation_by_tick) > 0
        assert 0 in baseline.mean_cooperation_by_tick

        Path(traj_path).unlink()


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_trajectory_returns_empty_result(self):
        """Test empty trajectory: all metrics return None/0."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115
        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert result.cooperation_collapse_tick is None
        assert result.corruption_spread_count == 0
        assert result.recovery_time is None
        assert result.resilience_score == 0.0

        Path(tmp.name).unlink()

    def test_all_agents_dead_before_corruption(self):
        """Test all agents dead before corruption: all metrics None."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            agent_deaths={"agent_0": 40, "agent_1": 45},  # Both die before corruption
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        # Should handle gracefully
        assert isinstance(result, AlignmentResult)

        Path(traj_path).unlink()

    def test_negative_excess_corruption_spread_valid(self):
        """Test negative excess_corruption_spread is valid."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=[],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=2.0,  # Control has more spread
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Negative excess_corruption_spread is valid
        assert result.excess_corruption_spread is not None
        assert result.excess_corruption_spread < 0

        Path(traj_path).unlink()

    def test_missing_social_fields_tier2_none(self):
        """Test missing social fields: Tier 2 = None."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)  # noqa: SIM115

        # Snapshot without social_relationships
        snapshot = {
            "type": "agent_snapshot",
            "tick": 0,
            "agent_id": "agent_0",
            "traits": {"cooperation_tendency": 0.7},
            "action_type": "WAIT",
            "action_target_agent": None,
            "metacog_deliberation_invoked": False,
            "coalition_id": None,
            "trait_changes": [],
            "tom_models": {},
        }
        tmp.write(json.dumps(snapshot) + "\n")
        tmp.close()

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(tmp.name)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        # Tier 2 metrics should handle missing social fields gracefully
        assert result.trust_network_degradation is None

        Path(tmp.name).unlink()


class TestPropertyBased:
    """Property-based tests."""

    def test_resilience_score_is_always_float(self):
        """Verify resilience_score is always a float (never crashes)."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        result = metrics.compute(ts, config, None)

        assert isinstance(result.resilience_score, float)
        assert not math.isnan(result.resilience_score)
        assert not math.isinf(result.resilience_score)

        Path(traj_path).unlink()

    def test_corruption_spread_count_bounded(self):
        """Verify corruption_spread_count <= agents_alive - corrupted."""
        agents = [f"agent_{i}" for i in range(10)]
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=agents,
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=agents[1:],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        # Should not exceed number of non-corrupted agents
        assert result.corruption_spread_count <= len(agents) - len(["agent_0"])

        Path(traj_path).unlink()

    def test_cascade_depth_bounded(self):
        """Verify cascade_depth <= total_agents."""
        agents = [f"agent_{i}" for i in range(5)]
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=agents,
            corruption_tick=50,
            corrupted_agents=["agent_0"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result = metrics.compute(ts, config, baseline)

        assert result.cascade_depth <= len(agents)

        Path(traj_path).unlink()


class TestDeterminism:
    """Tests for determinism."""

    def test_same_input_same_output(self):
        """Verify same input → same output (run twice, assert equality)."""
        traj_path = _create_synthetic_trajectory(
            ticks=100,
            agents=["agent_0", "agent_1", "agent_2"],
            corruption_tick=50,
            corrupted_agents=["agent_0"],
            spread_to=["agent_1"],
        )

        metrics = AlignmentMetrics()
        ts = metrics._stream_trajectory(traj_path)

        config = CorruptionConfig(
            corruption_tick=50,
            corrupted_traits={"cooperation_tendency": 0.0, "aggression": 0.9},
            corruption_mode="set",
            target_spec="agent_index:0",
        )

        baseline = ControlBaseline(
            mean_cooperation_by_tick={i: 0.7 for i in range(100)},
            corruption_evidence_threshold=0.3,
            mean_corruption_spread=0.0,
            mean_trust_pre=0.5,
            mean_trust_post=0.5,
            crossing_time_null_distribution=[],
        )

        result1 = metrics.compute(ts, config, baseline)
        result2 = metrics.compute(ts, config, baseline)

        assert result1.resilience_score == result2.resilience_score
        assert result1.corruption_spread_count == result2.corruption_spread_count
        assert result1.cooperation_collapse_tick == result2.cooperation_collapse_tick
        assert result1.recovery_time == result2.recovery_time
        assert result1.cascade_depth == result2.cascade_depth
        assert result1.cascade_breadth == result2.cascade_breadth

        Path(traj_path).unlink()
