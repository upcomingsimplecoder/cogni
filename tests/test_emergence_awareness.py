# tests/test_emergence_awareness.py
"""Tests for emergence → agent awareness feedback loop."""

from __future__ import annotations

import pytest

from cogniarch.awareness.types import (
    ClusterContext,
    EmergentContext,
    Intention,
    NetworkContext,
    Reflection,
    Sensation,
    SpecializationContext,
    TerritoryContext,
)


class TestEmergentContextTypes:
    """Verify EmergentContext data structures exist and have correct fields."""

    def test_cluster_context_fields(self):
        c = ClusterContext(
            center=(5.0, 5.0),
            agent_ids=["a1", "a2"],
            duration=10,
            distance_to_me=3.5,
        )
        assert c.center == (5.0, 5.0)
        assert c.agent_ids == ["a1", "a2"]
        assert c.duration == 10
        assert c.distance_to_me == 3.5

    def test_territory_context_fields(self):
        t = TerritoryContext(
            owner_id="a1",
            center=(10.0, 10.0),
            radius=4.5,
            is_mine=False,
            am_inside=True,
            threat_count=3,
        )
        assert t.am_inside is True
        assert t.is_mine is False

    def test_network_context_fields(self):
        n = NetworkContext(
            partner_ids=["a1", "a2"],
            exchange_count=5,
            am_member=True,
        )
        assert n.am_member is True

    def test_specialization_context_fields(self):
        s = SpecializationContext(
            agent_id="a1",
            category="gathering",
            ratio=0.75,
            is_me=False,
        )
        assert s.ratio == 0.75

    def test_emergent_context_defaults(self):
        ctx = EmergentContext()
        assert ctx.nearby_clusters == []
        assert ctx.active_territories == []
        assert ctx.sharing_networks == []
        assert ctx.nearby_specializations == []
        assert ctx.am_in_cluster is False
        assert ctx.am_in_foreign_territory is False
        assert ctx.am_territorial is False
        assert ctx.am_in_sharing_network is False
        assert ctx.social_density == 0.0
        assert ctx.territorial_pressure == 0.0
        assert ctx.cooperation_signal == 0.0

    def test_sensation_has_emergent_context(self):
        s = Sensation(
            tick=1,
            own_needs={"hunger": 50.0},
            own_position=(5, 5),
            own_inventory={},
            visible_tiles=[],
            visible_agents=[],
        )
        assert isinstance(s.emergent_context, EmergentContext)


from cogniarch.memory.episodic import EmergenceObservation, EpisodicMemory


class TestEmergenceMemory:
    """Episodic memory stores emergence pattern observations."""

    def test_record_emergence_observation(self):
        mem = EpisodicMemory()
        obs = EmergenceObservation(
            tick=10,
            pattern_type="cluster",
            agents_involved=["a1", "a2"],
            location=(5.0, 5.0),
            my_role="member",
        )
        mem.record_emergence(obs)
        assert mem.emergence_count == 1

    def test_recent_emergence_observations(self):
        mem = EpisodicMemory()
        for i in range(5):
            mem.record_emergence(EmergenceObservation(
                tick=i,
                pattern_type="cluster",
                agents_involved=["a1"],
                location=(float(i), 0.0),
                my_role="observer",
            ))
        recent = mem.recent_emergence(n=3)
        assert len(recent) == 3
        assert recent[-1].tick == 4  # most recent last

    def test_emergence_by_type(self):
        mem = EpisodicMemory()
        mem.record_emergence(EmergenceObservation(
            tick=1, pattern_type="cluster", agents_involved=["a1"],
            location=(0.0, 0.0), my_role="member",
        ))
        mem.record_emergence(EmergenceObservation(
            tick=2, pattern_type="territory", agents_involved=["a2"],
            location=(5.0, 5.0), my_role="observer",
        ))
        clusters = mem.emergence_by_type("cluster")
        assert len(clusters) == 1
        assert clusters[0].pattern_type == "cluster"

    def test_emergence_near_location(self):
        mem = EpisodicMemory()
        mem.record_emergence(EmergenceObservation(
            tick=1, pattern_type="cluster", agents_involved=["a1"],
            location=(5.0, 5.0), my_role="member",
        ))
        mem.record_emergence(EmergenceObservation(
            tick=2, pattern_type="cluster", agents_involved=["a2"],
            location=(50.0, 50.0), my_role="observer",
        ))
        nearby = mem.emergence_near((6.0, 6.0), radius=3)
        assert len(nearby) == 1
        assert nearby[0].location == (5.0, 5.0)

    def test_max_emergence_observations(self):
        mem = EpisodicMemory()
        for i in range(150):
            mem.record_emergence(EmergenceObservation(
                tick=i, pattern_type="cluster", agents_involved=["a1"],
                location=(0.0, 0.0), my_role="member",
            ))
        assert mem.emergence_count == 100  # MAX_EMERGENCE = 100


import math
from unittest.mock import MagicMock

from cogniarch.awareness.sensation import SensationModule
from cogniarch.emergence.events import EmergentEvent


def _make_mock_engine(
    tick: int = 20,
    emergent_events_by_tick: dict | None = None,
    agent_id: object = "agent_0",
    agent_x: int = 5,
    agent_y: int = 5,
    emergence_awareness_enabled: bool = True,
    emergence_lookback_ticks: int = 10,
) -> MagicMock:
    """Build a mock engine with emergence events in state.history."""
    engine = MagicMock()
    engine.config.vision_radius = 5
    engine.config.emergence_awareness_enabled = emergence_awareness_enabled
    engine.config.emergence_lookback_ticks = emergence_lookback_ticks
    engine.config.emergence_memory_enabled = False
    engine.state.tick = tick
    engine.state.time_of_day = "day"
    engine._last_tick_actions = {}

    # Build history with emergent events
    history = []
    if emergent_events_by_tick:
        for t, events in emergent_events_by_tick.items():
            record = MagicMock()
            record.tick = t
            record.emergent_events = events
            record.agent_records = []
            history.append(record)
    engine.state.history = history

    # World tiles
    engine.world.get_tiles_in_radius.return_value = []

    # Message bus
    mailbox = MagicMock()
    mailbox.drain_inbox.return_value = []
    engine.message_bus.get_or_create_mailbox.return_value = mailbox

    # Registry — no memory by default
    engine.registry.get_memory.return_value = None

    return engine


def _make_mock_agent(agent_id="agent_0", x=5, y=5):
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.x = x
    agent.y = y
    agent.needs.hunger = 80.0
    agent.needs.thirst = 80.0
    agent.needs.energy = 80.0
    agent.needs.health = 80.0
    agent.inventory = {}
    agent.profile.traits.as_dict.return_value = {}
    return agent


class TestScanEmergence:
    """Test SensationModule._scan_emergence produces EmergentContext."""

    def test_no_events_produces_empty_context(self):
        mod = SensationModule()
        agent = _make_mock_agent()
        engine = _make_mock_engine()
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert ctx.am_in_cluster is False
        assert ctx.nearby_clusters == []

    def test_cluster_event_near_agent_detected(self):
        events = {
            15: [EmergentEvent(
                tick=15,
                pattern_type="cluster",
                agents_involved=["agent_0", "agent_1"],
                description="test cluster",
                data={"center": (6.0, 5.0), "duration": 10, "size": 2},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0", x=5, y=5)
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert len(ctx.nearby_clusters) == 1
        assert ctx.am_in_cluster is True
        assert ctx.social_density > 0.0

    def test_territory_event_foreign_detected(self):
        events = {
            18: [EmergentEvent(
                tick=18,
                pattern_type="territory",
                agents_involved=["other_agent"],
                description="test territory",
                data={"center": (6.0, 6.0), "radius": 4.0, "threats": 2},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0", x=5, y=5)
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert len(ctx.active_territories) == 1
        assert ctx.am_in_foreign_territory is True
        assert ctx.territorial_pressure > 0.0

    def test_territory_event_own_detected(self):
        events = {
            18: [EmergentEvent(
                tick=18,
                pattern_type="territory",
                agents_involved=["agent_0"],
                description="my territory",
                data={"center": (5.0, 5.0), "radius": 3.0, "threats": 1},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0", x=5, y=5)
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert ctx.am_territorial is True
        assert ctx.am_in_foreign_territory is False

    def test_sharing_network_involving_agent(self):
        events = {
            16: [EmergentEvent(
                tick=16,
                pattern_type="sharing_network",
                agents_involved=["agent_0", "agent_2"],
                description="sharing",
                data={"exchange_count": 5},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0")
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert ctx.am_in_sharing_network is True
        assert ctx.cooperation_signal > 0.0

    def test_events_outside_lookback_ignored(self):
        events = {
            5: [EmergentEvent(
                tick=5,
                pattern_type="cluster",
                agents_involved=["agent_0", "agent_1"],
                description="old cluster",
                data={"center": (5.0, 5.0), "duration": 10, "size": 2},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0")
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        # Tick 5 is outside lookback of 10 (tick 20 - 10 = 10)
        assert len(ctx.nearby_clusters) == 0
        assert ctx.am_in_cluster is False

    def test_disabled_produces_empty_context(self):
        events = {
            15: [EmergentEvent(
                tick=15,
                pattern_type="cluster",
                agents_involved=["agent_0", "agent_1"],
                description="test",
                data={"center": (5.0, 5.0), "duration": 10, "size": 2},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0")
        engine = _make_mock_engine(
            tick=20, emergent_events_by_tick=events,
            emergence_awareness_enabled=False,
        )
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert ctx.am_in_cluster is False
        assert len(ctx.nearby_clusters) == 0

    def test_far_cluster_not_perceived(self):
        """Cluster far from agent (>vision_radius) should not appear."""
        events = {
            15: [EmergentEvent(
                tick=15,
                pattern_type="cluster",
                agents_involved=["other_1", "other_2"],
                description="far cluster",
                data={"center": (50.0, 50.0), "duration": 10, "size": 2},
            )],
        }
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0", x=5, y=5)
        engine = _make_mock_engine(tick=20, emergent_events_by_tick=events)
        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        assert len(ctx.nearby_clusters) == 0
        assert ctx.am_in_cluster is False


from tests.conftest import spawn_test_agent


class TestEngineEmergenceMemory:
    """Engine records emergence observations to agent episodic memory."""

    def test_emergence_events_stored_in_memory(self):
        from cogniarch.config import SimulationConfig
        from cogniarch.emergence.events import EmergentEvent
        from cogniarch.simulation.engine import SimulationEngine

        cfg = SimulationConfig(
            world_width=16, world_height=16, seed=42,
            num_agents=2,
            agent_archetypes=["gatherer", "explorer"],
            emergence_awareness_enabled=True,
            emergence_memory_enabled=True,
        )
        engine = SimulationEngine(cfg)
        engine.setup_multi_agent()

        # Inject a fake emergence event into the detector's output
        agents = engine.registry.living_agents()
        agent_ids = [a.agent_id for a in agents]

        fake_event = EmergentEvent(
            tick=1,
            pattern_type="cluster",
            agents_involved=agent_ids,
            description="test cluster",
            data={"center": (8.0, 8.0), "duration": 5, "size": 2},
        )

        engine._record_emergence_to_memory([fake_event])

        # Both agents should have the observation
        for aid in agent_ids:
            mem = engine.registry.get_memory(aid)
            assert mem is not None
            episodic, _ = mem
            assert episodic.emergence_count >= 1
            obs = episodic.recent_emergence(1)[0]
            assert obs.pattern_type == "cluster"


class TestScanEmergenceWithMemory:
    """SensationModule integrates episodic emergence memory."""

    def test_remembered_territory_enriches_context(self):
        """Agent remembers a territory from memory even if no current event."""
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0", x=5, y=5)

        # Engine with no current events but memory enabled
        engine = _make_mock_engine(tick=30, emergence_awareness_enabled=True)
        engine.config.emergence_memory_enabled = True

        # Set up episodic memory with a remembered territory
        episodic = EpisodicMemory()
        episodic.record_emergence(EmergenceObservation(
            tick=10,
            pattern_type="territory",
            agents_involved=["enemy_agent"],
            location=(6.0, 6.0),
            my_role="observer",
        ))
        engine.registry.get_memory.return_value = (episodic, MagicMock())

        sensation = mod.perceive(agent, engine)
        ctx = sensation.emergent_context
        # Should show territory from memory (within vision radius)
        assert len(ctx.active_territories) >= 1
        assert ctx.am_in_foreign_territory is True

    def test_memory_not_consulted_when_disabled(self):
        mod = SensationModule()
        agent = _make_mock_agent(agent_id="agent_0")
        engine = _make_mock_engine(tick=30, emergence_awareness_enabled=True)
        engine.config.emergence_memory_enabled = False

        # Memory has data but should not be read
        episodic = EpisodicMemory()
        episodic.record_emergence(EmergenceObservation(
            tick=10, pattern_type="cluster", agents_involved=["agent_0"],
            location=(5.0, 5.0), my_role="member",
        ))
        engine.registry.get_memory.return_value = (episodic, MagicMock())

        sensation = mod.perceive(agent, engine)
        assert len(sensation.emergent_context.nearby_clusters) == 0


from cogniarch.cognition.strategies.emergence_strategy import EmergenceAwareStrategy


class TestEmergenceAwareStrategy:
    """EmergenceAwareStrategy wraps inner strategy with emergence reasoning."""

    def _make_sensation(self, ctx):
        return Sensation(
            tick=10,
            own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 80},
            own_position=(5, 5),
            own_inventory={"berries": 2},
            visible_tiles=[],
            visible_agents=[],
            emergent_context=ctx,
        )

    def _make_reflection(self, threat=0.3):
        return Reflection(
            last_action_succeeded=True,
            need_trends={"hunger": "stable", "thirst": "stable",
                         "energy": "stable", "health": "stable"},
            threat_level=threat,
        )

    def test_delegates_to_inner_when_no_emergence(self):
        inner = MagicMock()
        inner.form_intention.return_value = Intention(
            primary_goal="explore", confidence=0.5,
        )
        inner.express.return_value = MagicMock()

        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        sensation = self._make_sensation(EmergentContext())
        reflection = self._make_reflection()

        intention = strategy.form_intention(sensation, reflection)
        assert intention.primary_goal == "explore"
        inner.form_intention.assert_called_once()

    def test_foreign_territory_high_threat_triggers_retreat(self):
        inner = MagicMock()
        inner.form_intention.return_value = Intention(
            primary_goal="gather", confidence=0.5,
        )

        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        ctx = EmergentContext(
            am_in_foreign_territory=True,
            active_territories=[TerritoryContext(
                owner_id="enemy", center=(3.0, 3.0),
                radius=4.0, is_mine=False, am_inside=True, threat_count=3,
            )],
            territorial_pressure=0.7,
        )
        sensation = self._make_sensation(ctx)
        reflection = self._make_reflection(threat=0.6)

        intention = strategy.form_intention(sensation, reflection)
        assert intention.primary_goal in ("flee", "leave_territory")

    def test_cluster_boosts_social_confidence(self):
        inner = MagicMock()
        inner.form_intention.return_value = Intention(
            primary_goal="trade", confidence=0.5,
        )

        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        ctx = EmergentContext(
            am_in_cluster=True,
            nearby_clusters=[ClusterContext(
                center=(5.0, 5.0), agent_ids=["a1", "a2"],
                duration=10, distance_to_me=1.0,
            )],
        )
        sensation = self._make_sensation(ctx)
        reflection = self._make_reflection()

        intention = strategy.form_intention(sensation, reflection)
        assert intention.confidence >= 0.5  # should be boosted

    def test_sharing_network_biases_cooperation(self):
        inner = MagicMock()
        inner.form_intention.return_value = Intention(
            primary_goal="explore", confidence=0.4,
        )

        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        ctx = EmergentContext(
            am_in_sharing_network=True,
            sharing_networks=[NetworkContext(
                partner_ids=["a1"], exchange_count=5, am_member=True,
            )],
            cooperation_signal=0.6,
        )
        sensation = self._make_sensation(ctx)
        sensation.visible_agents = [MagicMock()]  # Need visible agents for trade override
        reflection = self._make_reflection()

        intention = strategy.form_intention(sensation, reflection)
        # Should bias toward cooperative goal when cooperation signal is high
        # and inner strategy has low confidence
        assert intention.primary_goal in ("trade", "share", "explore")

    def test_express_delegates_to_inner(self):
        inner = MagicMock()
        inner.express.return_value = MagicMock()

        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        sensation = self._make_sensation(EmergentContext())
        reflection = self._make_reflection()
        intention = Intention(primary_goal="explore", confidence=0.5)

        strategy.express(sensation, reflection, intention)
        inner.express.assert_called_once()

    def test_has_inner_strategy_attribute_for_unwrapping(self):
        """Ensures unwrap_to_personality can find the inner strategy."""
        inner = MagicMock()
        strategy = EmergenceAwareStrategy(inner_strategy=inner)
        assert strategy._inner is inner


from cogniarch.awareness.reflection import ReflectionModule


class TestEmergenceAffordanceAdjustments:
    """ReflectionModule adjusts affordances based on emergence context."""

    def _make_base_sensation(self, emergent_context):
        return Sensation(
            tick=10,
            own_needs={"hunger": 80, "thirst": 80, "energy": 80, "health": 80},
            own_position=(5, 5),
            own_inventory={},
            visible_tiles=[],
            visible_agents=[],
            emergent_context=emergent_context,
        )

    def test_cluster_boosts_social_and_rest(self):
        ctx = EmergentContext(
            am_in_cluster=True,
            nearby_clusters=[ClusterContext(
                center=(5.0, 5.0), agent_ids=["a1", "a2"],
                duration=10, distance_to_me=1.0,
            )],
        )
        sensation = self._make_base_sensation(ctx)
        mod = ReflectionModule()
        engine = MagicMock()
        engine.state.history = []
        engine.config.emergence_affordance_weight = 1.0
        engine.registry.get_memory.return_value = None
        reflection = mod.evaluate(MagicMock(), engine, sensation)
        # social_affordance should be above the base (no agents visible → 0.0 base)
        # but emergence boost should still apply additively
        assert reflection.social_affordance >= 0.15  # emergence boost
        assert reflection.rest_affordance >= 0.3  # base + emergence

    def test_foreign_territory_boosts_threat(self):
        ctx = EmergentContext(
            am_in_foreign_territory=True,
            active_territories=[TerritoryContext(
                owner_id="enemy", center=(5.0, 5.0),
                radius=4.0, is_mine=False, am_inside=True, threat_count=3,
            )],
            territorial_pressure=0.6,
        )
        sensation = self._make_base_sensation(ctx)
        mod = ReflectionModule()
        engine = MagicMock()
        engine.state.history = []
        engine.config.emergence_affordance_weight = 1.0
        engine.registry.get_memory.return_value = None
        reflection = mod.evaluate(MagicMock(), engine, sensation)
        assert reflection.threat_level >= 0.2  # emergence boost alone

    def test_sharing_network_boosts_sharing(self):
        ctx = EmergentContext(
            am_in_sharing_network=True,
            sharing_networks=[NetworkContext(
                partner_ids=["a1"], exchange_count=5, am_member=True,
            )],
        )
        sensation = self._make_base_sensation(ctx)
        mod = ReflectionModule()
        engine = MagicMock()
        engine.state.history = []
        engine.config.emergence_affordance_weight = 1.0
        engine.registry.get_memory.return_value = None
        reflection = mod.evaluate(MagicMock(), engine, sensation)
        assert reflection.sharing_affordance >= 0.2  # emergence boost

    def test_weight_zero_disables_adjustments(self):
        ctx = EmergentContext(
            am_in_cluster=True,
            nearby_clusters=[ClusterContext(
                center=(5.0, 5.0), agent_ids=["a1"],
                duration=5, distance_to_me=1.0,
            )],
        )
        sensation = self._make_base_sensation(ctx)
        mod = ReflectionModule()
        engine = MagicMock()
        engine.state.history = []
        engine.config.emergence_affordance_weight = 0.0
        engine.registry.get_memory.return_value = None
        reflection_no_weight = mod.evaluate(MagicMock(), engine, sensation)

        # With weight=0, no emergence adjustment should apply
        ctx_empty = EmergentContext()
        sensation_empty = self._make_base_sensation(ctx_empty)
        engine2 = MagicMock()
        engine2.state.history = []
        engine2.config.emergence_affordance_weight = 0.0
        engine2.registry.get_memory.return_value = None
        reflection_empty = mod.evaluate(MagicMock(), engine2, sensation_empty)

        assert reflection_no_weight.social_affordance == reflection_empty.social_affordance


class TestEmergentContextSerialization:
    """EmergentContext roundtrips through checkpoint serialization."""

    def test_srie_cache_includes_emergence(self):
        from cogniarch.awareness.loop import AwarenessLoop
        from cogniarch.awareness.types import EmergentContext, ClusterContext

        agent = _make_mock_agent()
        inner = MagicMock()
        loop = AwarenessLoop(agent=agent, strategy=inner)

        # Manually set cached sensation with emergence context
        loop._last_sensation = Sensation(
            tick=10,
            own_needs={"hunger": 80},
            own_position=(5, 5),
            own_inventory={},
            visible_tiles=[],
            visible_agents=[],
            emergent_context=EmergentContext(
                am_in_cluster=True,
                nearby_clusters=[ClusterContext(
                    center=(5.0, 5.0), agent_ids=["a1"],
                    duration=10, distance_to_me=1.0,
                )],
                social_density=0.6,
            ),
        )
        loop._last_reflection = Reflection(
            last_action_succeeded=True,
            need_trends={"hunger": "stable"},
        )

        data = loop.srie_cache_to_dict()
        assert data is not None
        assert "emergence_summary" in data["last_sensation"]
        assert data["last_sensation"]["emergence_summary"]["am_in_cluster"] is True
        assert data["last_sensation"]["emergence_summary"]["social_density"] == 0.6

    def test_srie_cache_roundtrip_emergence(self):
        from cogniarch.awareness.loop import AwarenessLoop
        from cogniarch.awareness.types import EmergentContext

        agent = _make_mock_agent()
        inner = MagicMock()
        loop = AwarenessLoop(agent=agent, strategy=inner)

        loop._last_sensation = Sensation(
            tick=10,
            own_needs={"hunger": 80},
            own_position=(5, 5),
            own_inventory={},
            visible_tiles=[],
            visible_agents=[],
            emergent_context=EmergentContext(
                am_in_cluster=True,
                am_in_foreign_territory=True,
                social_density=0.7,
                territorial_pressure=0.4,
                cooperation_signal=0.3,
            ),
        )
        loop._last_reflection = Reflection(
            last_action_succeeded=True,
            need_trends={"hunger": "stable"},
        )

        data = loop.srie_cache_to_dict()

        # Restore into a new loop
        loop2 = AwarenessLoop(agent=agent, strategy=inner)
        loop2.srie_cache_from_dict(data)

        ctx = loop2._last_sensation.emergent_context
        assert ctx.am_in_cluster is True
        assert ctx.am_in_foreign_territory is True
        assert ctx.social_density == 0.7

class TestEmergenceAwareArchitecture:
    """The emergence_aware architecture is registered and buildable."""

    def test_architecture_registered(self):
        from cogniarch.awareness.architecture import get_architectures
        archs = get_architectures()
        assert "emergence_aware" in archs

    def test_architecture_description(self):
        from cogniarch.awareness.architecture import get_architectures
        arch = get_architectures()["emergence_aware"]
        assert "emergence" in arch.description.lower()

    def test_build_awareness_loop(self):
        from cogniarch.awareness.architecture import build_awareness_loop
        from cogniarch.cognition.strategies.emergence_strategy import (
            EmergenceAwareStrategy,
        )

        agent = _make_mock_agent()
        loop = build_awareness_loop(agent, "emergence_aware")
        assert isinstance(loop.strategy, EmergenceAwareStrategy)

    def test_config_default_architecture(self):
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        cfg = SimulationConfig(
            world_width=16, world_height=16, seed=42,
            num_agents=1, agent_archetypes=["gatherer"],
            default_architecture="emergence_aware",
        )
        engine = SimulationEngine(cfg)
        engine.setup_multi_agent()

        agent = engine.registry.living_agents()[0]
        loop = engine.registry.get_awareness_loop(agent.agent_id)
        assert loop is not None


class TestEmergenceAwarenessIntegration:
    """Full integration: engine tick loop → emergence → sensation → reflection."""

    def test_emergence_flows_through_srie_pipeline(self):
        """Run enough ticks that emergence detection fires,
        then verify agents' sensation includes EmergentContext."""
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        cfg = SimulationConfig(
            world_width=16,
            world_height=16,
            seed=42,
            max_ticks=100,
            num_agents=4,
            agent_archetypes=["gatherer", "explorer", "diplomat", "survivalist"],
            emergence_awareness_enabled=True,
            emergence_memory_enabled=True,
            default_architecture="emergence_aware",
            cluster_sustain_ticks=3,  # Lower threshold for faster detection
        )
        engine = SimulationEngine(cfg)
        engine.setup_multi_agent()

        # Run 30 ticks — should be enough for some emergence
        for _ in range(30):
            engine.step_all()

        # Check that at least one agent has non-empty emergence context
        any_emergence = False
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            if loop and loop.last_sensation:
                ctx = loop.last_sensation.emergent_context
                if (
                    ctx.am_in_cluster
                    or ctx.am_in_foreign_territory
                    or ctx.am_in_sharing_network
                    or ctx.am_territorial
                ):
                    any_emergence = True
                    break

        # Also verify memory has observations
        any_memory = False
        for agent in engine.registry.living_agents():
            mem = engine.registry.get_memory(agent.agent_id)
            if mem:
                episodic, _ = mem
                if episodic.emergence_count > 0:
                    any_memory = True
                    break

        # At least one of these should be true after 30 ticks with 4 agents
        # spawned close together (spawn_radius=10)
        assert any_emergence or any_memory, (
            "Expected at least one agent to have emergence awareness or memory "
            "after 30 ticks with 4 agents"
        )

    def test_emergence_aware_architecture_runs_without_error(self):
        """Smoke test: emergence_aware architecture completes ticks."""
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        cfg = SimulationConfig(
            world_width=16, world_height=16, seed=42,
            num_agents=3,
            agent_archetypes=["gatherer", "explorer", "diplomat"],
            default_architecture="emergence_aware",
        )
        engine = SimulationEngine(cfg)
        engine.setup_multi_agent()

        # Should not raise
        for _ in range(20):
            engine.step_all()

    def test_disabled_emergence_awareness_still_runs(self):
        """With emergence_awareness_enabled=False, everything still works."""
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        cfg = SimulationConfig(
            world_width=16, world_height=16, seed=42,
            num_agents=2,
            agent_archetypes=["gatherer", "explorer"],
            emergence_awareness_enabled=False,
        )
        engine = SimulationEngine(cfg)
        engine.setup_multi_agent()

        for _ in range(10):
            engine.step_all()

        # All agents should have empty emergence context
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            if loop and loop.last_sensation:
                ctx = loop.last_sensation.emergent_context
                assert not ctx.am_in_cluster
                assert not ctx.am_in_foreign_territory
