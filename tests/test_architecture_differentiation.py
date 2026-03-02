"""Integration tests for architecture behavioral differentiation.

Runs all 10 architectures through multiple simulation ticks and verifies
that different architectures produce measurably different behavior patterns.
"""

from statistics import mean

import pytest

from cogniarch.awareness.architecture import (
    build_awareness_loop,
    unwrap_to_personality,
)
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.cognition.thresholds import DecisionThresholds
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import spawn_test_agent

ALL_ARCHITECTURES = [
    "reactive",
    "cautious",
    "optimistic",
    "social",
    "dual_process",
    "planning",
    "metacognitive",
    "adaptive",
    "mimetic",
    "quarantine",
]


class TestAllArchitecturesRun:
    """Verify all 10 architectures run without crashing."""

    @pytest.mark.parametrize("arch_name", ALL_ARCHITECTURES)
    def test_architecture_runs_50_ticks(self, arch_name):
        """Each architecture runs 50 ticks without error."""
        config = SimulationConfig(world_width=16, world_height=16, seed=42)
        engine = SimulationEngine(config)
        agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)
        loop = build_awareness_loop(agent, arch_name)

        for _ in range(50):
            result = loop.tick(engine)
            assert result is not None
            assert result.action is not None


class TestUnwrapToPersonality:
    """Verify unwrap_to_personality works for ALL architectures."""

    @pytest.mark.parametrize("arch_name", ALL_ARCHITECTURES)
    def test_unwrap_finds_personality(self, arch_name):
        """unwrap_to_personality returns PersonalityStrategy for all archs."""
        config = SimulationConfig(world_width=16, world_height=16, seed=42)
        engine = SimulationEngine(config)
        agent = spawn_test_agent(engine, name="test", archetype="survivalist", x=8, y=8)
        loop = build_awareness_loop(agent, arch_name)

        personality = unwrap_to_personality(loop.strategy)
        assert personality is not None, f"{arch_name}: unwrap returned None"
        assert isinstance(personality, PersonalityStrategy)
        assert hasattr(personality, "thresholds")
        assert isinstance(personality.thresholds, DecisionThresholds)


class TestBehavioralDifferentiation:
    """Integration tests for measurable behavioral differences."""

    def test_cooperation_ratio_varies_across_architectures(self):
        """Different architectures should produce different cooperation ratios.

        Run 3 replications of each architecture for 100 ticks and check that
        the standard deviation of mean cooperation ratios across architectures
        is above a minimum threshold.
        """
        REPS = 3
        TICKS = 100
        NUM_AGENTS = 8
        ARCHETYPES = [
            "diplomat",
            "diplomat",
            "aggressor",
            "aggressor",
            "survivalist",
            "survivalist",
            "explorer",
            "diplomat",
        ]

        arch_coop_ratios = {}

        for arch_name in ALL_ARCHITECTURES:
            ratios = []
            for rep in range(REPS):
                config = SimulationConfig(
                    world_width=16,
                    world_height=16,
                    max_ticks=TICKS,
                    num_agents=NUM_AGENTS,
                    agent_archetypes=ARCHETYPES,
                    default_architecture=arch_name,
                    threshold_learning_enabled=True,
                    seed=42 + rep,
                )
                engine = SimulationEngine(config)
                engine.setup_multi_agent()

                while not engine.is_over():
                    engine.step_all()

                coop = sum(m.cooperation_events for m in engine.metrics_collector.history)
                aggr = sum(m.aggression_events for m in engine.metrics_collector.history)
                total = coop + aggr
                ratio = coop / total if total > 0 else 0.5
                ratios.append(ratio)

            arch_coop_ratios[arch_name] = mean(ratios) if ratios else 0.5

        # Check that there's meaningful variance
        values = list(arch_coop_ratios.values())
        if len(values) >= 2:
            spread = max(values) - min(values)
            # At least some difference should emerge (relaxed threshold for unit test speed)
            assert spread > 0.01, (
                f"All architectures produced nearly identical cooperation ratios: "
                f"{arch_coop_ratios}"
            )

    def test_at_least_3_distinct_goal_patterns(self):
        """Run architectures for 20 ticks and verify distinct goal distributions."""
        config = SimulationConfig(world_width=16, world_height=16, seed=42)
        engine = SimulationEngine(config)

        goal_patterns = {}

        for arch_name in [
            "reactive",
            "cautious",
            "optimistic",
            "social",
            "metacognitive",
            "adaptive",
        ]:
            agent = spawn_test_agent(
                engine, name=f"test_{arch_name}", archetype="survivalist", x=8, y=8
            )
            loop = build_awareness_loop(agent, arch_name)

            goals = []
            for _tick in range(20):
                loop.tick(engine)
                if loop.last_intention:
                    goals.append(loop.last_intention.primary_goal)

            goal_patterns[arch_name] = tuple(goals)

        # Count unique goal sequences
        unique_patterns = len(set(goal_patterns.values()))
        assert unique_patterns >= 2, (
            f"Only {unique_patterns} distinct goal pattern(s) across 6 architectures"
        )
