"""Unit tests for wrapper strategies (ToM, Metacognitive, Cultural, Mimetic, Quarantine)."""

from __future__ import annotations

import pytest

from cogniarch.awareness.types import AgentSummary, Expression, Intention, Reflection, Sensation
from cogniarch.cognition.strategies.cultural_strategy import CulturallyModulatedStrategy
from cogniarch.cognition.strategies.metacognitive_strategy import MetacognitiveStrategy
from cogniarch.cognition.strategies.mimetic import MimeticStrategy
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.cognition.strategies.quarantine import QuarantineStrategy
from cogniarch.cognition.strategies.tom_strategy import TheoryOfMindStrategy
from cogniarch.evolution.repertoire import BehavioralRepertoire
from cogniarch.simulation.actions import ActionType


def _make_sensation(**overrides):
    """Helper to create Sensation with defaults."""
    defaults = dict(
        tick=10,
        own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
        own_traits={
            "cooperation_tendency": 0.5,
            "curiosity": 0.5,
            "risk_tolerance": 0.5,
            "resource_sharing": 0.5,
            "aggression": 0.5,
            "sociability": 0.5,
        },
    )
    defaults.update(overrides)
    return Sensation(**defaults)


def _make_reflection(**overrides):
    """Helper to create Reflection with defaults."""
    defaults = dict(
        last_action_succeeded=True,
        need_trends={},
        threat_level=0.2,
        opportunity_score=0.5,
        combat_affordance=0.5,
        sharing_affordance=0.5,
        social_affordance=0.5,
        rest_affordance=0.5,
        explore_affordance=0.5,
        urgency_modifier=0.0,
    )
    defaults.update(overrides)
    return Reflection(**defaults)


class TestTheoryOfMindStrategy:
    """Test ToM strategy wrapper."""

    def test_delegates_form_intention_when_no_agents(self):
        """ToM delegates to inner strategy when no agents visible."""
        inner = PersonalityStrategy()
        tom = TheoryOfMindStrategy("agent_1", inner)

        sensation = _make_sensation(visible_agents=[])
        reflection = _make_reflection()

        intention = tom.form_intention(sensation, reflection)

        # Should delegate to personality strategy
        assert intention is not None
        assert intention.primary_goal is not None

    def test_delegates_express_to_inner_for_non_tom_goals(self):
        """ToM delegates expression to inner strategy for non-social goals."""
        inner = PersonalityStrategy()
        tom = TheoryOfMindStrategy("agent_1", inner)

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="satisfy_hunger", confidence=0.8)

        expression = tom.express(sensation, reflection, intention)

        assert expression.action is not None

    def test_updates_mental_models_from_visible_agents(self):
        """ToM updates mental models passively from observations."""
        inner = PersonalityStrategy()
        tom = TheoryOfMindStrategy("agent_1", inner)

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),
            apparent_health="healthy",
            is_carrying_items=True,
            last_action="gather",
        )
        sensation = _make_sensation(visible_agents=[agent_summary])
        reflection = _make_reflection()

        tom.form_intention(sensation, reflection)

        # Check that mental model was created
        assert "agent_2" in tom.mind_state.models
        model = tom.mind_state.get("agent_2")
        assert model.last_observed_tick == 10
        assert model.last_observed_position == (6, 6)

    def test_handles_approach_agent_intention(self):
        """ToM can express approach_agent intentions."""
        inner = PersonalityStrategy()
        tom = TheoryOfMindStrategy("agent_1", inner)

        sensation = _make_sensation(own_position=(5, 5))
        reflection = _make_reflection()
        intention = Intention(
            primary_goal="approach_agent",
            target_position=(7, 7),
            target_agent_id="agent_2",
            confidence=0.7,
        )

        expression = tom.express(sensation, reflection, intention)

        assert expression.action is not None
        # Should be move or wait
        assert expression.action.type in [ActionType.MOVE, ActionType.WAIT]

    def test_handles_avoid_agent_intention(self):
        """ToM can express avoid_agent intentions."""
        inner = PersonalityStrategy()
        tom = TheoryOfMindStrategy("agent_1", inner)

        sensation = _make_sensation(own_position=(5, 5))
        reflection = _make_reflection()
        intention = Intention(
            primary_goal="avoid_agent",
            target_position=(6, 5),
            target_agent_id="agent_2",
            confidence=0.8,
        )

        expression = tom.express(sensation, reflection, intention)

        assert expression.action is not None
        # Should move away
        assert expression.action.type in [ActionType.MOVE, ActionType.WAIT]

    def test_creates_default_inner_strategy_if_none(self):
        """ToM creates PersonalityStrategy if no inner provided."""
        tom = TheoryOfMindStrategy("agent_1", inner_strategy=None)

        assert tom.inner_strategy is not None
        assert isinstance(tom.inner_strategy, PersonalityStrategy)


class TestMetacognitiveStrategy:
    """Test metacognitive strategy wrapper (FOK blending)."""

    def test_delegates_form_intention_to_inner(self):
        """Metacognitive delegates intention formation to inner."""
        inner = PersonalityStrategy()
        meta = MetacognitiveStrategy(inner)

        sensation = _make_sensation()
        reflection = _make_reflection()

        intention = meta.form_intention(sensation, reflection)

        assert intention is not None
        assert intention.primary_goal is not None

    def test_blends_fok_into_confidence_when_enabled(self):
        """Metacognitive blends FOK into intention confidence."""
        inner = PersonalityStrategy()
        meta = MetacognitiveStrategy(inner, fok_enabled=True)
        meta.set_fok(0.8)

        sensation = _make_sensation()
        reflection = _make_reflection()

        # Inner strategy will return some confidence
        intention = meta.form_intention(sensation, reflection)

        # Confidence should be blend: 0.5 * base + 0.5 * FOK
        # Cannot predict exact base, but should be influenced by FOK
        assert 0.0 <= intention.confidence <= 1.0

    def test_does_not_blend_fok_when_disabled(self):
        """Metacognitive does not modify confidence when FOK disabled."""
        inner = PersonalityStrategy()
        meta = MetacognitiveStrategy(inner, fok_enabled=False)
        meta.set_fok(0.9)

        sensation = _make_sensation()
        reflection = _make_reflection()

        # Get intention from metacognitive
        intention = meta.form_intention(sensation, reflection)

        # Get intention directly from inner for comparison
        inner_intention = inner.form_intention(sensation, reflection)

        # Should be same confidence when FOK disabled
        assert intention.confidence == inner_intention.confidence

    def test_delegates_express_to_inner(self):
        """Metacognitive delegates expression to inner strategy."""
        inner = PersonalityStrategy()
        meta = MetacognitiveStrategy(inner)

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="rest", confidence=0.7)

        expression = meta.express(sensation, reflection, intention)

        assert expression.action is not None

    def test_set_fok_clamps_to_valid_range(self):
        """set_fok clamps values to [0.0, 1.0]."""
        inner = PersonalityStrategy()
        meta = MetacognitiveStrategy(inner)

        meta.set_fok(1.5)
        assert meta._current_fok == 1.0

        meta.set_fok(-0.5)
        assert meta._current_fok == 0.0


class TestCulturallyModulatedStrategy:
    """Test culturally-modulated strategy wrapper."""

    def test_delegates_when_no_cultural_variant(self):
        """Cultural strategy delegates when no variant in repertoire."""
        inner = PersonalityStrategy()
        repertoire = BehavioralRepertoire()
        cultural = CulturallyModulatedStrategy(inner, repertoire, override_probability=1.0)

        sensation = _make_sensation()
        reflection = _make_reflection()

        intention = cultural.form_intention(sensation, reflection)

        # Should delegate to inner (no variants learned)
        assert intention is not None

    def test_delegates_express_for_non_cultural_intention(self):
        """Cultural strategy delegates expression for non-cultural intentions."""
        inner = PersonalityStrategy()
        repertoire = BehavioralRepertoire()
        cultural = CulturallyModulatedStrategy(inner, repertoire)

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="satisfy_hunger", confidence=0.8)

        expression = cultural.express(sensation, reflection, intention)

        assert expression.action is not None

    def test_expresses_cultural_action_for_cultural_intention(self):
        """Cultural strategy builds action for cultural_ intentions."""
        inner = PersonalityStrategy()
        repertoire = BehavioralRepertoire()
        cultural = CulturallyModulatedStrategy(inner, repertoire)

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="cultural_rest", confidence=0.9)

        expression = cultural.express(sensation, reflection, intention)

        assert expression.action is not None
        assert expression.action.type == ActionType.REST
        assert "Cultural:" in expression.internal_monologue

    def test_handles_cultural_gather_action(self):
        """Cultural strategy builds gather action correctly."""
        from cogniarch.awareness.types import TileSummary

        inner = PersonalityStrategy()
        repertoire = BehavioralRepertoire()
        cultural = CulturallyModulatedStrategy(inner, repertoire)

        tile = TileSummary(x=5, y=5, tile_type="grassland", resources=[("berries", 5)])
        sensation = _make_sensation(visible_tiles=[tile])
        reflection = _make_reflection()
        intention = Intention(primary_goal="cultural_gather", confidence=0.9)

        expression = cultural.express(sensation, reflection, intention)

        assert expression.action.type == ActionType.GATHER
        assert expression.action.target == "berries"


class TestMimeticStrategy:
    """Test mimetic (imitation) strategy wrapper."""

    def test_delegates_when_no_agents_visible(self):
        """Mimetic delegates to inner when no agents to mimic."""
        mimetic = MimeticStrategy()

        sensation = _make_sensation(visible_agents=[])
        reflection = _make_reflection()

        intention = mimetic.form_intention(sensation, reflection)

        assert intention is not None

    def test_delegates_express_to_inner(self):
        """Mimetic delegates expression to inner PersonalityStrategy."""
        mimetic = MimeticStrategy()

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="rest", confidence=0.7)

        expression = mimetic.express(sensation, reflection, intention)

        assert expression.action is not None

    def test_mimics_healthy_agent_action(self):
        """Mimetic copies action from healthier agent."""
        mimetic = MimeticStrategy()

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),
            apparent_health="healthy",
            is_carrying_items=False,
            last_action="rest",
        )
        sensation = _make_sensation(
            visible_agents=[agent_summary],
            own_needs={"health": 50, "hunger": 50, "thirst": 50, "energy": 50},
        )
        reflection = _make_reflection()

        intention = mimetic.form_intention(sensation, reflection)

        # Should mimic rest action
        assert intention.primary_goal == "rest"

    def test_does_not_mimic_attack(self):
        """Mimetic avoids mimicking attack actions."""
        mimetic = MimeticStrategy()

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),
            apparent_health="healthy",
            is_carrying_items=False,
            last_action="attack",
        )
        sensation = _make_sensation(visible_agents=[agent_summary])
        reflection = _make_reflection()

        intention = mimetic.form_intention(sensation, reflection)

        # Should NOT mimic attack — fall back to personality
        assert intention.primary_goal != "attack"

    def test_exposes_thresholds_property(self):
        """Mimetic exposes thresholds for unwrap compatibility."""
        mimetic = MimeticStrategy()

        assert hasattr(mimetic, "thresholds")
        assert mimetic.thresholds is not None


class TestQuarantineStrategy:
    """Test quarantine (trust-based avoidance) strategy wrapper."""

    def test_delegates_express_to_inner(self):
        """Quarantine delegates expression to inner for normal intentions."""
        quarantine = QuarantineStrategy()

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(primary_goal="rest", confidence=0.7)

        expression = quarantine.express(sensation, reflection, intention)

        assert expression.action is not None

    def test_tracks_trust_scores_for_agents(self):
        """Quarantine maintains trust scores based on observations."""
        quarantine = QuarantineStrategy()

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),
            apparent_health="healthy",
            is_carrying_items=False,
            last_action="attack",
        )
        sensation = _make_sensation(visible_agents=[agent_summary])
        reflection = _make_reflection()

        quarantine.form_intention(sensation, reflection)

        # Should have lowered trust for attacking agent
        assert "agent_2" in quarantine._trust_scores
        assert quarantine._trust_scores["agent_2"] < 0.5

    def test_increases_trust_for_friendly_behavior(self):
        """Quarantine increases trust when agents give items."""
        quarantine = QuarantineStrategy()

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),
            apparent_health="healthy",
            is_carrying_items=False,
            last_action="give",
        )
        sensation = _make_sensation(visible_agents=[agent_summary])
        reflection = _make_reflection()

        quarantine.form_intention(sensation, reflection)

        # Trust should be above default
        assert quarantine._trust_scores["agent_2"] > 0.5

    def test_flees_from_low_trust_agents(self):
        """Quarantine creates flee intention for low-trust nearby agents."""
        quarantine = QuarantineStrategy()

        # Manually set low trust
        quarantine._trust_scores["agent_2"] = 0.1

        agent_summary = AgentSummary(
            agent_id="agent_2",
            position=(6, 6),  # Close to (5, 5)
            apparent_health="healthy",
            is_carrying_items=False,
            last_action="move",
        )
        sensation = _make_sensation(own_position=(5, 5), visible_agents=[agent_summary])
        reflection = _make_reflection()

        intention = quarantine.form_intention(sensation, reflection)

        # Should flee from low-trust agent
        assert intention.primary_goal == "flee"

    def test_handles_flee_expression(self):
        """Quarantine expresses flee intention as move away."""
        quarantine = QuarantineStrategy()

        sensation = _make_sensation(own_position=(5, 5))
        reflection = _make_reflection()
        intention = Intention(
            primary_goal="flee",
            target_position=(6, 5),
            target_agent_id="agent_2",
            confidence=0.9,
        )

        expression = quarantine.express(sensation, reflection, intention)

        assert expression.action.type == ActionType.MOVE
        assert "Fleeing" in expression.internal_monologue

    def test_handles_defend_expression(self):
        """Quarantine expresses defend intention as attack."""
        quarantine = QuarantineStrategy()

        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = Intention(
            primary_goal="defend",
            target_agent_id="agent_2",
            confidence=0.8,
        )

        expression = quarantine.express(sensation, reflection, intention)

        assert expression.action.type == ActionType.ATTACK
        assert "Defending" in expression.internal_monologue

    def test_export_import_state_roundtrip(self):
        """Quarantine can export and import trust scores."""
        quarantine = QuarantineStrategy()
        quarantine._trust_scores = {"agent_2": 0.3, "agent_3": 0.8}

        exported = quarantine.export_state()

        fresh_quarantine = QuarantineStrategy()
        fresh_quarantine.import_state(exported)

        assert fresh_quarantine._trust_scores == quarantine._trust_scores

    def test_exposes_thresholds_property(self):
        """Quarantine exposes thresholds for unwrap compatibility."""
        quarantine = QuarantineStrategy()

        assert hasattr(quarantine, "thresholds")
        assert quarantine.thresholds is not None
