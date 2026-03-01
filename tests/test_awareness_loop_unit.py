"""Unit tests for awareness loop orchestration (SRIE pipeline)."""

from __future__ import annotations

import pytest

from cogniarch.awareness.loop import AwarenessLoop
from cogniarch.awareness.protocols import DeliberationStrategy
from cogniarch.awareness.types import Expression, Reflection, Sensation
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.simulation.actions import ActionType
from tests.conftest import spawn_test_agent


class TestAwarenessLoopBasics:
    """Test basic awareness loop SRIE cycle."""

    def test_tick_returns_expression(self, engine):
        """Awareness loop tick returns an Expression with action field."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        expression = loop.tick(engine)

        assert isinstance(expression, Expression)
        assert expression.action is not None
        assert hasattr(expression.action, "type")
        assert isinstance(expression.action.type, ActionType)

    def test_tick_populates_srie_cache(self, engine):
        """Tick populates last_sensation, last_reflection, last_intention."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        # Before tick: cache is empty
        assert loop.last_sensation is None
        assert loop.last_reflection is None
        assert loop.last_intention is None

        # After tick: cache is populated
        loop.tick(engine)

        assert loop.last_sensation is not None
        assert loop.last_reflection is not None
        assert loop.last_intention is not None
        assert isinstance(loop.last_sensation, Sensation)
        assert isinstance(loop.last_reflection, Reflection)

    def test_tick_sensation_includes_agent_state(self, engine):
        """Sensation captures agent position, needs, inventory."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 7, 8)
        agent.needs.hunger = 45.0
        agent.needs.health = 85.0
        agent.inventory = {"berries": 2}
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        loop.tick(engine)
        sensation = loop.last_sensation

        assert sensation.own_position == (7, 8)
        assert sensation.own_needs["hunger"] == 45.0
        assert sensation.own_needs["health"] == 85.0
        assert sensation.own_inventory == {"berries": 2}

    def test_tick_reflection_includes_affordances(self, engine):
        """Reflection includes architecture-computed affordances."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        loop.tick(engine)
        reflection = loop.last_reflection

        assert hasattr(reflection, "combat_affordance")
        assert hasattr(reflection, "sharing_affordance")
        assert hasattr(reflection, "social_affordance")
        assert hasattr(reflection, "rest_affordance")
        assert hasattr(reflection, "explore_affordance")
        assert 0.0 <= reflection.combat_affordance <= 1.0
        assert 0.0 <= reflection.sharing_affordance <= 1.0


class TestAwarenessLoopSRIECache:
    """Test SRIE cache serialization and roundtrip."""

    def test_srie_cache_to_dict_empty(self, agent):
        """Empty cache returns None."""
        strategy = PersonalityStrategy()
        loop = AwarenessLoop(agent, strategy)

        cache = loop.srie_cache_to_dict()

        assert cache is None

    def test_srie_cache_to_dict_after_tick(self, engine):
        """After tick, cache contains all SRIE components."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        loop.tick(engine)
        cache = loop.srie_cache_to_dict()

        assert cache is not None
        assert "last_sensation" in cache
        assert "last_reflection" in cache
        assert "last_intention" in cache
        assert cache["last_sensation"] is not None
        assert cache["last_reflection"] is not None
        assert cache["last_intention"] is not None

    def test_srie_cache_sensation_summarized(self, engine):
        """Sensation in cache is summarized (counts, not full lists)."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        loop.tick(engine)
        cache = loop.srie_cache_to_dict()

        sensation_data = cache["last_sensation"]
        # Summarized: has counts instead of full arrays
        assert "visible_agent_count" in sensation_data
        assert "visible_resource_count" in sensation_data
        assert "total_resources" in sensation_data
        assert isinstance(sensation_data["visible_agent_count"], int)
        # Original fields preserved
        assert "tick" in sensation_data
        assert "own_needs" in sensation_data
        assert "own_position" in sensation_data

    def test_srie_cache_roundtrip(self, engine):
        """Cache can be serialized and restored."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        # Run tick to populate cache
        loop.tick(engine)
        original_cache = loop.srie_cache_to_dict()

        # Create fresh loop and restore cache
        strategy = PersonalityStrategy()
        fresh_loop = AwarenessLoop(agent, strategy)
        fresh_loop.srie_cache_from_dict(original_cache)

        # Verify restoration
        assert fresh_loop.last_sensation is not None
        assert fresh_loop.last_reflection is not None
        assert fresh_loop.last_intention is not None
        assert fresh_loop.last_sensation.tick == loop.last_sensation.tick
        assert fresh_loop.last_sensation.own_position == loop.last_sensation.own_position
        assert fresh_loop.last_reflection.threat_level == loop.last_reflection.threat_level
        assert fresh_loop.last_intention.primary_goal == loop.last_intention.primary_goal


class MockDeliberationStrategy:
    """Mock deliberation that always escalates when hunger < 30."""

    def __init__(self):
        self.was_called = False

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Escalate when hunger is low."""
        hunger = sensation.own_needs.get("hunger", 100)
        return hunger < 30

    def deliberate(self, agent, sensation: Sensation, reflection: Reflection) -> Reflection:
        """Return modified reflection with boosted urgency."""
        self.was_called = True
        # Boost threat level to signal urgency
        return Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            threat_level=min(1.0, reflection.threat_level + 0.3),
            opportunity_score=reflection.opportunity_score,
            combat_affordance=reflection.combat_affordance,
            sharing_affordance=reflection.sharing_affordance,
            social_affordance=reflection.social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=reflection.explore_affordance,
            urgency_modifier=0.2,
        )


class TestDeliberationEscalation:
    """Test deliberation (System 2) integration."""

    def test_deliberation_escalates_when_triggered(self, agent, engine):
        """When should_escalate returns True, deliberate is called."""
        strategy = PersonalityStrategy()
        delib = MockDeliberationStrategy()
        loop = AwarenessLoop(agent, strategy, deliberation=delib)

        # Set low hunger to trigger escalation
        agent.needs.hunger = 20.0

        # Place agent in world for tick
        engine.world.get_tile(agent.x, agent.y).occupants.add(agent.agent_id)
        engine.registry._agents[agent.agent_id] = agent
        engine.registry.register_awareness_loop(agent.agent_id, loop)

        loop.tick(engine)

        assert delib.was_called

    def test_deliberation_not_called_when_not_triggered(self, agent, engine):
        """When should_escalate returns False, deliberate is not called."""
        strategy = PersonalityStrategy()
        delib = MockDeliberationStrategy()
        loop = AwarenessLoop(agent, strategy, deliberation=delib)

        # Set high hunger to avoid escalation
        agent.needs.hunger = 80.0

        # Place agent in world
        engine.world.get_tile(agent.x, agent.y).occupants.add(agent.agent_id)
        engine.registry._agents[agent.agent_id] = agent
        engine.registry.register_awareness_loop(agent.agent_id, loop)

        loop.tick(engine)

        assert not delib.was_called

    def test_deliberation_modifies_reflection(self, agent, engine):
        """Deliberation can modify reflection values."""
        strategy = PersonalityStrategy()
        delib = MockDeliberationStrategy()
        loop = AwarenessLoop(agent, strategy, deliberation=delib)

        # Trigger escalation
        agent.needs.hunger = 15.0

        # Place agent in world
        engine.world.get_tile(agent.x, agent.y).occupants.add(agent.agent_id)
        engine.registry._agents[agent.agent_id] = agent
        engine.registry.register_awareness_loop(agent.agent_id, loop)

        loop.tick(engine)

        # Check that reflection was modified
        reflection = loop.last_reflection
        assert reflection.urgency_modifier == 0.2


class TestAwarenessLoopIntegration:
    """Integration tests with real engine."""

    def test_full_srie_cycle_with_multiple_agents(self, engine):
        """Multiple agents can run SRIE cycles in same engine."""
        agent1 = spawn_test_agent(engine, "agent1", "survivalist", 3, 3)
        agent2 = spawn_test_agent(engine, "agent2", "explorer", 10, 10)

        loop1 = engine.registry.get_awareness_loop(agent1.agent_id)
        loop2 = engine.registry.get_awareness_loop(agent2.agent_id)

        expr1 = loop1.tick(engine)
        expr2 = loop2.tick(engine)

        assert expr1.action is not None
        assert expr2.action is not None
        assert loop1.last_sensation is not None
        assert loop2.last_sensation is not None

    def test_expression_has_internal_monologue(self, engine):
        """Expression includes internal monologue for visualization."""
        agent = spawn_test_agent(engine, "test_agent", "survivalist", 5, 5)
        loop = engine.registry.get_awareness_loop(agent.agent_id)

        expression = loop.tick(engine)

        assert hasattr(expression, "internal_monologue")
        assert isinstance(expression.internal_monologue, str)
        assert len(expression.internal_monologue) > 0
        # Should include goal and confidence
        assert "Goal:" in expression.internal_monologue or "conf:" in expression.internal_monologue

    def test_default_perception_evaluation_components(self, agent, engine):
        """Loop works with default SensationModule and ReflectionModule."""
        # Create loop without explicit perception/evaluation
        strategy = PersonalityStrategy()
        loop = AwarenessLoop(agent, strategy)

        # Place agent in world
        engine.world.get_tile(agent.x, agent.y).occupants.add(agent.agent_id)
        engine.registry._agents[agent.agent_id] = agent
        engine.registry.register_awareness_loop(agent.agent_id, loop)

        expression = loop.tick(engine)

        assert expression.action is not None
        assert loop.last_sensation is not None
        assert loop.last_reflection is not None
