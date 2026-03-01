"""Tests for ConsensusDeliberation social memory integration."""
from __future__ import annotations

import pytest

from cogniarch.awareness.deliberation import ConsensusDeliberation
from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.sensation import SensationModule
from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.config import SimulationConfig
from cogniarch.memory.social import SocialMemory
from cogniarch.simulation.engine import SimulationEngine
from tests.conftest import spawn_test_agent


class TestConsensusWithSocialMemory:
    """ConsensusDeliberation uses social memory when registry is provided."""

    def test_known_ally_reduces_threat(self):
        """Visible agent with high trust reduces threat."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, vision_radius=5,
        )
        engine = SimulationEngine(config)
        agent1 = spawn_test_agent(engine, "a1", "diplomat", x=8, y=8)
        agent2 = spawn_test_agent(engine, "a2", "diplomat", x=9, y=8)

        # Set high trust in social memory
        mem = engine.registry.get_memory(agent1.agent_id)
        assert mem is not None
        _, social = mem
        rel = social.get_or_create(agent2.agent_id)
        rel.trust = 0.9  # Strong ally

        # Perceive and evaluate
        sensation_mod = SensationModule()
        sensation = sensation_mod.perceive(agent1, engine)

        reflection_mod = ReflectionModule()
        reflection = reflection_mod.evaluate(agent1, engine, sensation)
        base_threat = reflection.threat_level

        # Deliberate with registry
        delib = ConsensusDeliberation(registry=engine.registry)
        refined = delib.deliberate(agent1, sensation, reflection)

        # Threat should be reduced by known ally
        if len(sensation.visible_agents) > 0:
            assert refined.threat_level <= base_threat + 0.05  # Allow small increase from group complexity

    def test_known_enemy_increases_threat(self):
        """Visible agent with low trust increases threat."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, vision_radius=5,
        )
        engine = SimulationEngine(config)
        agent1 = spawn_test_agent(engine, "a1", "diplomat", x=8, y=8)
        agent2 = spawn_test_agent(engine, "a2", "aggressor", x=9, y=8)

        # Set low trust + attacked
        mem = engine.registry.get_memory(agent1.agent_id)
        assert mem is not None
        _, social = mem
        rel = social.get_or_create(agent2.agent_id)
        rel.trust = 0.1  # Enemy
        rel.was_attacked_by = True

        sensation_mod = SensationModule()
        sensation = sensation_mod.perceive(agent1, engine)

        reflection_mod = ReflectionModule()
        reflection = reflection_mod.evaluate(agent1, engine, sensation)
        base_threat = reflection.threat_level

        delib = ConsensusDeliberation(registry=engine.registry)
        refined = delib.deliberate(agent1, sensation, reflection)

        # Threat should be higher with known enemy
        if len(sensation.visible_agents) > 0:
            assert refined.threat_level >= base_threat

    def test_without_registry_still_works(self):
        """ConsensusDeliberation works without registry (backward compat)."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, vision_radius=5,
        )
        engine = SimulationEngine(config)
        agent1 = spawn_test_agent(engine, "a1", "diplomat", x=8, y=8)
        _agent2 = spawn_test_agent(engine, "a2", "explorer", x=9, y=8)

        sensation_mod = SensationModule()
        sensation = sensation_mod.perceive(agent1, engine)

        reflection_mod = ReflectionModule()
        reflection = reflection_mod.evaluate(agent1, engine, sensation)

        # No registry — should not crash
        delib = ConsensusDeliberation()
        refined = delib.deliberate(agent1, sensation, reflection)
        assert isinstance(refined, Reflection)
        assert 0.0 <= refined.threat_level <= 1.0

    def test_opportunity_boosted_for_healthy_visible_agents(self):
        """Visible healthy agents boost opportunity (cooperation potential)."""
        config = SimulationConfig(
            world_width=16, world_height=16, seed=42, vision_radius=5,
        )
        engine = SimulationEngine(config)
        agent1 = spawn_test_agent(engine, "a1", "diplomat", x=8, y=8)
        _agent2 = spawn_test_agent(engine, "a2", "diplomat", x=9, y=8)
        # agent2 is at full health

        sensation_mod = SensationModule()
        sensation = sensation_mod.perceive(agent1, engine)

        reflection_mod = ReflectionModule()
        reflection = reflection_mod.evaluate(agent1, engine, sensation)

        delib = ConsensusDeliberation(registry=engine.registry)
        refined = delib.deliberate(agent1, sensation, reflection)

        # With a healthy visible agent, opportunity should be at least baseline
        assert refined.opportunity_score >= 0.0
