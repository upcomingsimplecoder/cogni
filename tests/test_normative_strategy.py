"""Unit tests for NormativeStrategy."""

import pytest

from cogniarch.awareness.types import AgentSummary, Intention, Reflection, Sensation, TileSummary
from cogniarch.cognition.strategies.normative_strategy import NormativeStrategy
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.cognition.thresholds import DecisionThresholds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sensation(**overrides) -> Sensation:
    defaults = dict(
        tick=10,
        own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
        own_traits={
            "aggression": 0.5,
            "sociability": 0.5,
            "resource_sharing": 0.5,
            "curiosity": 0.5,
            "risk_tolerance": 0.5,
            "cooperation_tendency": 0.5,
        },
    )
    defaults.update(overrides)
    return Sensation(**defaults)


def _make_reflection(**overrides) -> Reflection:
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
        norm_conformity=None,
        norm_violation_observed=None,
    )
    defaults.update(overrides)
    return Reflection(**defaults)


def _make_agent(
    agent_id="agent_1", position=(6, 5), health="healthy", last_action="", **kwargs
) -> AgentSummary:
    return AgentSummary(
        agent_id=agent_id,
        position=position,
        apparent_health=health,
        is_carrying_items=False,
        last_action=last_action,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Returns Intention and inherits PersonalityStrategy
# ---------------------------------------------------------------------------


class TestReturnsIntention:
    """form_intention always returns an Intention."""

    def test_default_returns_intention(self):
        strategy = NormativeStrategy()
        result = strategy.form_intention(_make_sensation(), _make_reflection())
        assert isinstance(result, Intention)

    def test_is_personality_subclass(self):
        assert issubclass(NormativeStrategy, PersonalityStrategy)

    def test_has_thresholds(self):
        strategy = NormativeStrategy()
        assert hasattr(strategy, "thresholds")
        assert isinstance(strategy.thresholds, DecisionThresholds)

    def test_returns_valid_goal(self):
        valid_prefixes = (
            "flee", "attack", "share_resources", "socialize",
            "explore", "rest", "wait", "consume_", "seek_", "gather",
        )
        strategy = NormativeStrategy()
        intention = strategy.form_intention(_make_sensation(), _make_reflection())
        assert any(intention.primary_goal.startswith(p) for p in valid_prefixes), (
            f"Unexpected goal: {intention.primary_goal}"
        )

    def test_no_approach_threaten_branch(self):
        """NormativeStrategy has no approach_threaten branch (removed in design)."""
        # Set up conditions that would trigger approach_threaten in PersonalityStrategy:
        # combat affordance high, aggression just above 0.5, agent NOT on same tile
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.75,
                "sociability": 0.3,
                "resource_sharing": 0.3,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.5,
            },
            visible_agents=[_make_agent(position=(7, 5))],  # not on same tile
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=0.5,
            combat_affordance=0.9,
        )
        strategy = NormativeStrategy()
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "approach_threaten"

    def test_confidence_in_range(self):
        """Confidence is always in [0, 1]."""
        strategy = NormativeStrategy()
        for conformity in [0.0, 0.3, 0.5, 0.8, 1.0]:
            for violation in [False, True]:
                reflection = _make_reflection(
                    norm_conformity=conformity,
                    norm_violation_observed=violation,
                )
                result = strategy.form_intention(_make_sensation(), reflection)
                assert 0.0 <= result.confidence <= 1.0, (
                    f"Confidence out of range: {result.confidence} "
                    f"(conformity={conformity}, violation={violation})"
                )


# ---------------------------------------------------------------------------
# 2. High conformity lowers share threshold (share more freely)
# ---------------------------------------------------------------------------


class TestHighConformityLowersShareThreshold:
    """High conformity makes sharing trigger more easily."""

    def _sharing_setup(self, conformity: float):
        """Configure for share boundary testing.

        resource_sharing=0.55, coop=0.55 → effective_sharing = 0.55 * 0.55 = 0.3025.
        Base share_generosity = 0.4. 0.3025 < 0.4 → no share with neutral conformity.

        With conformity=1.0:
          effective_share = 0.4 - (1.0 - 0.5) * 0.2 = 0.4 - 0.1 = 0.3
          0.3025 > 0.3 → share.
        """
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.2,
                "sociability": 0.5,
                "resource_sharing": 0.55,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.55,
            },
            own_inventory={"berries": 2},
            own_position=(5, 5),
            visible_agents=[_make_agent(position=(5, 5), health="injured")],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=conformity,
            sharing_affordance=0.8,
            combat_affordance=0.0,  # Gate out attack
        )
        return sensation, reflection

    def test_no_share_with_neutral_conformity(self):
        """effective_sharing=0.3025 < base threshold 0.4 → no share."""
        strategy = NormativeStrategy()
        sensation, reflection = self._sharing_setup(conformity=0.5)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "share_resources"

    def test_shares_with_high_conformity(self):
        """conformity=1.0 → effective_share = 0.4 - 0.1 = 0.3. 0.3025 > 0.3 → share."""
        strategy = NormativeStrategy()
        sensation, reflection = self._sharing_setup(conformity=1.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "share_resources"

    def test_conformity_0_8_lowers_share_threshold(self):
        """conformity=0.8 → effective_share = 0.4 - (0.8-0.5)*0.2 = 0.4 - 0.06 = 0.34.
        0.3025 < 0.34 → still no share.
        conformity=0.95 → effective_share = 0.4 - (0.95-0.5)*0.2 = 0.4 - 0.09 = 0.31.
        0.3025 < 0.31 → still no share.
        conformity=1.0 → effective_share = 0.4 - 0.1 = 0.30 → 0.3025 > 0.30 → share.
        """
        strategy = NormativeStrategy()
        sensation_08, reflection_08 = self._sharing_setup(conformity=0.8)
        sensation_10, reflection_10 = self._sharing_setup(conformity=1.0)

        result_08 = strategy.form_intention(sensation_08, reflection_08)
        result_10 = NormativeStrategy().form_intention(sensation_10, reflection_10)

        assert result_08.primary_goal != "share_resources"
        assert result_10.primary_goal == "share_resources"


# ---------------------------------------------------------------------------
# 3. Low conformity raises share threshold (harder to share)
# ---------------------------------------------------------------------------


class TestLowConformityRaisesShareThreshold:
    """Low conformity makes sharing harder to trigger."""

    def test_low_conformity_raises_threshold(self):
        """High conformity allows share; low conformity raises it back above effective_sharing.

        resource_sharing=0.55, coop=0.55 → effective_sharing=0.3025.
        conformity=1.0: effective_share = 0.3 → share triggers.
        conformity=0.1: effective_share = 0.4 + (0.3-0.1)*0.15 = 0.4 + 0.03 = 0.43 → no share.
        """
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.2,
                "sociability": 0.5,
                "resource_sharing": 0.55,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.55,
            },
            own_inventory={"berries": 2},
            own_position=(5, 5),
            visible_agents=[_make_agent(position=(5, 5), health="injured")],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )
        reflection_high = _make_reflection(
            threat_level=0.0,
            norm_conformity=1.0,
            sharing_affordance=0.8,
            combat_affordance=0.0,
        )
        reflection_low = _make_reflection(
            threat_level=0.0,
            norm_conformity=0.1,
            sharing_affordance=0.8,
            combat_affordance=0.0,
        )

        strategy = NormativeStrategy()
        high_result = strategy.form_intention(sensation, reflection_high)
        low_result = NormativeStrategy().form_intention(sensation, reflection_low)

        assert high_result.primary_goal == "share_resources"
        assert low_result.primary_goal != "share_resources"

    def test_zero_conformity_maximum_threshold_raise(self):
        """conformity=0.0: effective_share = 0.4 + (0.3-0.0)*0.15 = 0.4 + 0.045 = 0.445.
        effective_sharing = 0.55 * 0.55 = 0.3025 → 0.3025 < 0.445 → no share.
        """
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.2,
                "sociability": 0.5,
                "resource_sharing": 0.55,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.55,
            },
            own_inventory={"berries": 2},
            own_position=(5, 5),
            visible_agents=[_make_agent(position=(5, 5), health="injured")],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=0.0,
            sharing_affordance=0.8,
            combat_affordance=0.0,
        )
        strategy = NormativeStrategy()
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "share_resources"


# ---------------------------------------------------------------------------
# 4. Violation observed lowers flee threshold slightly
# ---------------------------------------------------------------------------


class TestViolationObservedLowersFleeThreshold:
    """norm_violation_observed=True makes flee trigger slightly sooner."""

    def test_violation_causes_flee_at_threshold_boundary(self):
        """risk_tol=0.5 → base effective_flee = 0.5 + 0.0 = 0.5.
        violation=True → effective_flee = 0.5 - 0.05 = 0.45.
        threat=0.47: no violation → 0.47 < 0.5 → no flee.
                      violation    → 0.47 > 0.45 → flee.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()

        reflection_no_violation = _make_reflection(
            threat_level=0.47, norm_conformity=0.5, norm_violation_observed=False
        )
        reflection_violation = _make_reflection(
            threat_level=0.47, norm_conformity=0.5, norm_violation_observed=True
        )

        no_viol_result = strategy.form_intention(sensation, reflection_no_violation)
        viol_result = NormativeStrategy().form_intention(sensation, reflection_violation)

        assert no_viol_result.primary_goal != "flee"
        assert viol_result.primary_goal == "flee"

    def test_no_violation_does_not_affect_flee_threshold(self):
        """violation_observed=False → no change to flee threshold."""
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        # threat=0.45 < base flee threshold 0.5 → no flee
        reflection = _make_reflection(
            threat_level=0.45, norm_conformity=0.5, norm_violation_observed=False
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "flee"

    def test_flee_confidence_scales_with_conformity(self):
        """Flee confidence incorporates conformity-based confidence scalar.

        conformity=1.0 → confidence = max(0.15, 1.0*0.7+0.3) = 1.0.
        threat=0.8: flee_conf = min(0.95, 1.0 * (0.6 + 0.8*0.3)) = min(0.95, 0.84) = 0.84.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(
            threat_level=0.8, norm_conformity=1.0, norm_violation_observed=False
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        assert result.confidence == pytest.approx(0.84, abs=0.02)


# ---------------------------------------------------------------------------
# 5. Conformity drives confidence
# ---------------------------------------------------------------------------


class TestConformityDrivesConfidence:
    """confidence = max(0.15, conformity * 0.7 + 0.3)."""

    def test_full_conformity_high_confidence(self):
        """conformity=1.0 → confidence = max(0.15, 0.7+0.3) = 1.0.
        Flee branch: min(0.95, 1.0 * (0.6 + 0.8*0.3)) = 0.84.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(threat_level=0.8, norm_conformity=1.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        assert result.confidence == pytest.approx(0.84, abs=0.02)

    def test_zero_conformity_low_confidence(self):
        """conformity=0.0 → confidence = max(0.15, 0.0+0.3) = 0.3.
        Flee branch: min(0.95, 0.3 * (0.6 + 0.8*0.3)) = 0.3 * 0.84 = 0.252.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(threat_level=0.8, norm_conformity=0.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        assert result.confidence == pytest.approx(0.252, abs=0.02)

    def test_minimum_confidence_floor(self):
        """Confidence floor is 0.15 — no conformity value drives it below that."""
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        # Even with a very negative conformity the floor holds
        reflection = _make_reflection(threat_level=0.0, norm_conformity=-5.0)
        result = strategy.form_intention(sensation, reflection)
        # Base confidence = max(0.15, ...) = 0.15; any multiplier ≥ 0.15 * 0.2
        assert result.confidence >= 0.15 * 0.2

    def test_confidence_monotonically_increases_with_conformity(self):
        """Higher conformity → higher confidence on the same branch (flee)."""
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        confidences = []
        for conf in [0.0, 0.3, 0.6, 1.0]:
            reflection = _make_reflection(
                threat_level=0.8,
                norm_conformity=conf,
            )
            result = strategy.form_intention(sensation, reflection)
            confidences.append(result.confidence)

        for i in range(1, len(confidences)):
            assert confidences[i] >= confidences[i - 1], (
                f"Confidence did not increase with conformity: {confidences}"
            )

    def test_mid_conformity_confidence(self):
        """conformity=0.5 → confidence = max(0.15, 0.5*0.7+0.3) = 0.65.
        Flee branch: min(0.95, 0.65 * (0.6 + 0.8*0.3)) = 0.65 * 0.84 = 0.546.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(threat_level=0.8, norm_conformity=0.5)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        assert result.confidence == pytest.approx(0.546, abs=0.02)


# ---------------------------------------------------------------------------
# 6. Missing metadata uses defaults gracefully
# ---------------------------------------------------------------------------


class TestMissingMetadataDefaults:
    """Strategy handles None/missing normative fields without errors."""

    def test_none_conformity_and_violation_returns_intention(self):
        """None fields default to 0.5 and False respectively."""
        strategy = NormativeStrategy()
        reflection = _make_reflection(norm_conformity=None, norm_violation_observed=None)
        result = strategy.form_intention(_make_sensation(), reflection)
        assert isinstance(result, Intention)

    def test_none_conformity_defaults_to_mid(self):
        """conformity=None → 0.5 → confidence = max(0.15, 0.5*0.7+0.3) = 0.65.
        Flee branch: min(0.95, 0.65 * (0.6 + 0.8*0.3)) = 0.546.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(
            threat_level=0.8, norm_conformity=None, norm_violation_observed=None
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        # conformity defaults to 0.5 → confidence=0.65 → flee_conf=0.546
        assert result.confidence == pytest.approx(0.546, abs=0.02)

    def test_none_violation_defaults_to_false(self):
        """violation=None → False → no flee threshold change.
        threat=0.47 < base flee threshold 0.5 → no flee.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(
            threat_level=0.47, norm_conformity=0.5, norm_violation_observed=None
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "flee"

    def test_reflection_without_normative_attrs_works(self):
        """Reflection built without normative fields (defaulting to None) is handled."""
        reflection = Reflection(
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
        strategy = NormativeStrategy()
        result = strategy.form_intention(_make_sensation(), reflection)
        assert isinstance(result, Intention)


# ---------------------------------------------------------------------------
# 7. Urgent needs override conformity (survival > norms)
# ---------------------------------------------------------------------------


class TestUrgentNeedsOverrideConformity:
    """Survival needs are prioritized above conformity-modulated social behaviors."""

    def test_critical_hunger_overrides_socialize(self):
        """Critical hunger triggers seek/gather even with high conformity (pro-social)."""
        strategy = NormativeStrategy()
        berry_tile = TileSummary(
            x=7, y=5, tile_type="grass", resources=[("berry_bush", 10)], occupants=[]
        )
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            visible_tiles=[berry_tile],
        )
        reflection = _make_reflection(
            threat_level=0.1,
            norm_conformity=1.0,  # Very conformist — would socialize if not urgent
            explore_affordance=0.8,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal in ("seek_hunger", "gather_hunger"), (
            f"Expected hunger-seeking, got: {result.primary_goal}"
        )

    def test_inventory_consumed_before_social(self):
        """Agent consumes from inventory rather than socializing, regardless of conformity."""
        strategy = NormativeStrategy()
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            own_inventory={"berries": 3},
        )
        reflection = _make_reflection(threat_level=0.0, norm_conformity=1.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "consume_hunger"

    def test_urgent_need_confidence_caps_at_0_9(self):
        """Urgent-need consume confidence is capped at 0.9 regardless of conformity."""
        strategy = NormativeStrategy()
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            own_inventory={"berries": 3},
        )
        # Even with conformity=1.0 (confidence=1.0), consume branch caps at 0.9
        reflection = _make_reflection(
            norm_conformity=1.0, norm_violation_observed=False, threat_level=0.0
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "consume_hunger"
        assert result.confidence <= 0.9

    def test_flee_overrides_urgent_needs(self):
        """Flee (priority 0) fires even when hunger is critical."""
        strategy = NormativeStrategy()
        berry_tile = TileSummary(
            x=7, y=5, tile_type="grass", resources=[("berry_bush", 10)], occupants=[]
        )
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            visible_tiles=[berry_tile],
        )
        reflection = _make_reflection(threat_level=0.9, norm_conformity=0.5)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"


# ---------------------------------------------------------------------------
# 8. Explore with conformist agent
# ---------------------------------------------------------------------------


class TestExploreWithConformistAgent:
    """Conformist agent with high curiosity reaches explore branch."""

    def test_explore_fires_with_curious_conformist(self):
        """High curiosity + explore affordance + high conformity → explore branch."""
        strategy = NormativeStrategy()
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.1,
                "sociability": 0.2,
                "resource_sharing": 0.2,
                "curiosity": 0.9,  # High curiosity
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.3,
            }
        )
        reflection = _make_reflection(
            threat_level=0.1,
            norm_conformity=0.9,
            norm_violation_observed=False,
            explore_affordance=0.8,
            opportunity_score=0.6,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "explore"

    def test_explore_confidence_scales_with_conformity(self):
        """Explore confidence = conformity-based confidence * 0.5.

        conformity=0.6 → confidence = max(0.15, 0.6*0.7+0.3) = 0.72.
        explore conf = 0.72 * 0.5 = 0.36.
        """
        strategy = NormativeStrategy()
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.1,
                "sociability": 0.2,
                "resource_sharing": 0.2,
                "curiosity": 0.9,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.3,
            }
        )
        reflection = _make_reflection(
            threat_level=0.1,
            norm_conformity=0.6,
            norm_violation_observed=False,
            explore_affordance=0.8,
            opportunity_score=0.6,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "explore"
        assert result.confidence == pytest.approx(0.36, abs=0.02)

    def test_explore_blocked_without_affordance(self):
        """Explore gate still applies — conformity does not bypass it."""
        strategy = NormativeStrategy()
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.1,
                "sociability": 0.2,
                "resource_sharing": 0.2,
                "curiosity": 0.9,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.3,
            }
        )
        # explore_affordance below EXPLORE_GATE (0.2), no declining needs
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=1.0,
            explore_affordance=0.1,
            opportunity_score=0.0,
            need_trends={},
        )
        result = strategy.form_intention(sensation, reflection)
        # Gate blocked; falls to default — still a valid Intention
        assert isinstance(result, Intention)


# ---------------------------------------------------------------------------
# 9. Low conformity makes attack easier
# ---------------------------------------------------------------------------


class TestLowConformityMakesAttackEasier:
    """Low conformity lowers the effective attack threshold."""

    def _near_threshold_aggression_setup(self, conformity: float) -> tuple:
        """Sensation with aggression just below base attack_aggression=0.7.

        aggression=0.68 < base 0.7 → no attack at neutral conformity.
        conformity=0.1 → effective_attack = 0.7 - (0.3-0.1)*0.1 = 0.7 - 0.02 = 0.68.
        0.68 > 0.68 is False (not strictly greater) → still no attack.

        Use conformity=0.0:
          effective_attack = 0.7 - 0.3*0.1 = 0.7 - 0.03 = 0.67.
          aggression=0.68 > 0.67 → attack triggers.
        """
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.68,
                "sociability": 0.3,
                "resource_sharing": 0.3,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.5,
            },
            own_position=(5, 5),
            visible_agents=[_make_agent(position=(5, 5))],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=conformity,
            combat_affordance=0.9,
            sharing_affordance=0.0,
        )
        return sensation, reflection

    def test_no_attack_with_neutral_conformity(self):
        """aggression=0.68 < base threshold 0.7 → no attack at conformity=0.5."""
        strategy = NormativeStrategy()
        sensation, reflection = self._near_threshold_aggression_setup(conformity=0.5)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "attack"

    def test_attacks_with_very_low_conformity(self):
        """conformity=0.0 → effective_attack = 0.7 - 0.03 = 0.67. 0.68 > 0.67 → attack."""
        strategy = NormativeStrategy()
        sensation, reflection = self._near_threshold_aggression_setup(conformity=0.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "attack"

    def test_attack_confidence_scales_with_conformity(self):
        """Attack confidence = conformity-based confidence * 0.7.

        conformity=0.0 → confidence = max(0.15, 0.0*0.7+0.3) = 0.3.
        attack_conf = 0.3 * 0.7 = 0.21.
        """
        strategy = NormativeStrategy()
        sensation, reflection = self._near_threshold_aggression_setup(conformity=0.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "attack"
        assert result.confidence == pytest.approx(0.21, abs=0.02)

    def test_affordance_gate_still_blocks_attack(self):
        """Combat affordance gate is still required — low conformity does not bypass it."""
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.68,
                "sociability": 0.3,
                "resource_sharing": 0.3,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.5,
            },
            own_position=(5, 5),
            visible_agents=[_make_agent(position=(5, 5))],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=0.0,
            combat_affordance=0.1,  # Below COMBAT_GATE=0.3
        )
        strategy = NormativeStrategy()
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "attack"


# ---------------------------------------------------------------------------
# 10. High conformity lowers socialize threshold
# ---------------------------------------------------------------------------


class TestHighConformityLowersSocializeThreshold:
    """High conformity makes socializing trigger more easily."""

    def _socialize_setup(self, conformity: float, sociability: float = 0.75) -> tuple:
        """Configure for socialize boundary testing.

        sociability=0.75, coop=0.6 → effective_sociability = 0.75 * 0.6 = 0.45.
        Base socialize_threshold=0.5. 0.45 < 0.5 → no socialize at neutral conformity.

        With conformity=1.0:
          effective_socialize = 0.5 - (1.0-0.5)*0.15 = 0.5 - 0.075 = 0.425.
          0.45 > 0.425 → socialize.
        """
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.1,
                "sociability": sociability,
                "resource_sharing": 0.3,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.6,
            },
            visible_agents=[_make_agent(position=(7, 5))],  # dist=2, not adjacent
        )
        reflection = _make_reflection(
            threat_level=0.0,
            norm_conformity=conformity,
            social_affordance=0.8,
            combat_affordance=0.0,
            sharing_affordance=0.0,
        )
        return sensation, reflection

    def test_no_socialize_with_neutral_conformity(self):
        """effective_sociability=0.45 < base threshold 0.5 → no socialize."""
        strategy = NormativeStrategy()
        sensation, reflection = self._socialize_setup(conformity=0.5)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "socialize"

    def test_socializes_with_high_conformity(self):
        """conformity=1.0: effective_socialize=0.425. 0.45 > 0.425 → socialize."""
        strategy = NormativeStrategy()
        sensation, reflection = self._socialize_setup(conformity=1.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "socialize"
