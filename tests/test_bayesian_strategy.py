"""Unit tests for BayesianStrategy."""

import pytest

from cogniarch.awareness.types import AgentSummary, Intention, Reflection, Sensation, TileSummary
from cogniarch.cognition.strategies.bayesian_strategy import BayesianStrategy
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
        belief_entropy=None,
        threat_variance=None,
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
# 1. Returns Intention
# ---------------------------------------------------------------------------


class TestReturnsIntention:
    """form_intention always returns an Intention."""

    def test_default_returns_intention(self):
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection()
        result = strategy.form_intention(sensation, reflection)
        assert isinstance(result, Intention)

    def test_is_personality_subclass(self):
        assert issubclass(BayesianStrategy, PersonalityStrategy)

    def test_has_thresholds(self):
        strategy = BayesianStrategy()
        assert hasattr(strategy, "thresholds")
        assert isinstance(strategy.thresholds, DecisionThresholds)

    def test_returns_valid_goal(self):
        valid_prefixes = (
            "flee", "attack", "approach_threaten", "share_resources",
            "socialize", "explore", "rest", "wait", "consume_", "seek_", "gather",
        )
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection()
        intention = strategy.form_intention(sensation, reflection)
        assert any(intention.primary_goal.startswith(p) for p in valid_prefixes), (
            f"Unexpected goal: {intention.primary_goal}"
        )


# ---------------------------------------------------------------------------
# 2. Confidence tracks entropy
# ---------------------------------------------------------------------------


class TestConfidenceTracksEntropy:
    """Confidence scales inversely with belief_entropy."""

    def test_zero_entropy_gives_high_confidence(self):
        """entropy=0.0 → confidence scalar=1.0, expect confidence near max for the branch."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(
            belief_entropy=0.0,
            explore_affordance=0.8,
            # Push into explore branch: high explore affordance, high curiosity via trait
        )
        sensation = _make_sensation(
            own_traits={
                "aggression": 0.2, "sociability": 0.2, "resource_sharing": 0.2,
                "curiosity": 0.9, "risk_tolerance": 0.5, "cooperation_tendency": 0.5,
            }
        )
        result_low_entropy = strategy.form_intention(sensation, reflection)

        strategy2 = BayesianStrategy()
        reflection_high = _make_reflection(
            belief_entropy=0.8,
            explore_affordance=0.8,
        )
        result_high_entropy = strategy2.form_intention(sensation, reflection_high)

        # Same branch (explore), but high-entropy confidence should be lower
        assert result_low_entropy.confidence >= result_high_entropy.confidence

    def test_high_entropy_reduces_confidence(self):
        """entropy=0.9 → confidence scalar=0.1."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(belief_entropy=0.9, threat_level=0.0)
        result = strategy.form_intention(sensation, reflection)
        # With entropy=0.9, confidence scalar=0.1. Any branch multiplies by ≤0.1.
        assert result.confidence <= 0.5

    def test_low_entropy_high_confidence(self):
        """entropy=0.1 → confidence scalar=0.9."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(belief_entropy=0.1, threat_level=0.0)
        result = strategy.form_intention(sensation, reflection)
        # With entropy=0.1, confidence scalar=0.9. Branches multiply by 0.9.
        assert result.confidence >= 0.09  # at minimum (wait branch: 0.9*0.2=0.18)

    def test_confidence_monotonically_decreases_with_entropy(self):
        """Confidence consistently decreases as entropy increases (same scenario)."""
        strategy = BayesianStrategy()
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 35},
        )
        # Low energy forces rest branch (confidence + 0.2) but capped at 0.9
        # Use flee branch for a pure confidence * multiplier
        confidences = []
        for entropy in [0.0, 0.2, 0.5, 0.8]:
            reflection = _make_reflection(
                belief_entropy=entropy,
                threat_level=0.8,  # Forces flee branch: confidence*(0.6+0.8*0.3)
            )
            result = strategy.form_intention(sensation, reflection)
            confidences.append(result.confidence)

        # Each step should be <= previous
        for i in range(1, len(confidences)):
            assert confidences[i] <= confidences[i - 1], (
                f"confidence increased from entropy step {i-1} to {i}: {confidences}"
            )


# ---------------------------------------------------------------------------
# 3. Works without Bayesian fields (None defaults)
# ---------------------------------------------------------------------------


class TestNoBayesianFields:
    """BayesianStrategy is robust when belief_entropy/threat_variance are None."""

    def test_no_bayesian_fields_returns_intention(self):
        """None fields fall back to 0.0 — strategy still produces valid output."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(belief_entropy=None, threat_variance=None)
        result = strategy.form_intention(sensation, reflection)
        assert isinstance(result, Intention)

    def test_no_bayesian_fields_confidence_is_full(self):
        """entropy=None → 0.0 → confidence scalar=1.0 → flee confidence at max."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        # High threat to force flee branch
        reflection = _make_reflection(
            belief_entropy=None, threat_variance=None, threat_level=0.9
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        # confidence = min(0.95, 1.0 * (0.6 + 0.9*0.3)) = min(0.95, 0.87) = 0.87
        assert result.confidence == pytest.approx(0.87, abs=0.01)

    def test_reflection_without_bayesian_attrs_works(self):
        """Reflection object with no bayesian attrs is handled via getattr default."""
        # Build a Reflection via normal constructor (bayesian fields default to None)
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
        strategy = BayesianStrategy()
        result = strategy.form_intention(_make_sensation(), reflection)
        assert isinstance(result, Intention)


# ---------------------------------------------------------------------------
# 4. Flees on high threat
# ---------------------------------------------------------------------------


class TestFleeOnHighThreat:
    """Agent flees when threat exceeds effective_flee threshold."""

    def test_flees_above_threshold(self):
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        # Default flee threshold = 0.5 + (0.5-0.5)*0.3 = 0.5. threat=0.7 > 0.5 → flee
        reflection = _make_reflection(threat_level=0.7)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"

    def test_does_not_flee_below_threshold(self):
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        # threat=0.3 < 0.5 → no flee
        reflection = _make_reflection(threat_level=0.3)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "flee"

    def test_high_variance_lowers_flee_threshold(self):
        """threat_variance > 0.1 shifts flee threshold down, causing flee at moderate threat."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        # Base effective_flee = 0.5. variance=0.5 → effective_flee -= 0.5*0.15 = 0.425
        # threat=0.45 > 0.425 → flee; without variance 0.45 < 0.5 → no flee
        reflection_no_var = _make_reflection(threat_level=0.45, threat_variance=0.0)
        reflection_with_var = _make_reflection(threat_level=0.45, threat_variance=0.5)

        no_var_result = strategy.form_intention(sensation, reflection_no_var)
        with_var_result = BayesianStrategy().form_intention(sensation, reflection_with_var)

        assert no_var_result.primary_goal != "flee"
        assert with_var_result.primary_goal == "flee"

    def test_flee_confidence_scales_with_entropy(self):
        """Flee confidence = min(0.95, confidence * (0.6 + threat * 0.3))."""
        strategy = BayesianStrategy()
        sensation = _make_sensation()
        reflection = _make_reflection(belief_entropy=0.5, threat_level=0.8)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "flee"
        # confidence = max(0.1, 1.0 - 0.5) = 0.5
        # flee_conf = min(0.95, 0.5 * (0.6 + 0.8*0.3)) = min(0.95, 0.5*0.84) = 0.42
        assert result.confidence == pytest.approx(0.42, abs=0.02)


# ---------------------------------------------------------------------------
# 5. Urgent needs override exploration
# ---------------------------------------------------------------------------


class TestUrgentNeedsOverrideExploration:
    """Survival needs take priority over exploration."""

    def test_hunger_overrides_explore(self):
        """Critical hunger triggers seek/gather, not explore."""
        strategy = BayesianStrategy()
        # Hunger = 5 (urgent), but no resource on map → falls through to default
        # Let's add a resource tile to trigger the seek branch
        berry_tile = TileSummary(
            x=7, y=5, tile_type="grass", resources=[("berry_bush", 10)], occupants=[]
        )
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            visible_tiles=[berry_tile],
        )
        reflection = _make_reflection(threat_level=0.1, explore_affordance=0.8)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal in ("seek_hunger", "gather_hunger"), (
            f"Expected hunger-seeking, got: {result.primary_goal}"
        )

    def test_inventory_item_consumed_first(self):
        """Agent consumes from inventory before seeking resource."""
        strategy = BayesianStrategy()
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            own_inventory={"berries": 3},
        )
        reflection = _make_reflection(threat_level=0.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "consume_hunger"

    def test_urgent_need_confidence_capped(self):
        """Urgent-need confidence is capped at 0.9 regardless of entropy."""
        strategy = BayesianStrategy()
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 5, "thirst": 60, "energy": 60},
            own_inventory={"berries": 3},
        )
        # Even with entropy=0.0 (confidence=1.0), consume branch caps at 0.9
        reflection = _make_reflection(belief_entropy=0.0, threat_level=0.0)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "consume_hunger"
        assert result.confidence <= 0.9

    def test_thirst_overrides_explore(self):
        """Critical thirst is treated as urgent."""
        strategy = BayesianStrategy()
        water_tile = TileSummary(
            x=5, y=7, tile_type="grass", resources=[("water_source", 10)], occupants=[]
        )
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 60, "thirst": 5, "energy": 60},
            visible_tiles=[water_tile],
        )
        reflection = _make_reflection(threat_level=0.0, explore_affordance=0.9)
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal in ("seek_thirst", "gather_thirst")


# ---------------------------------------------------------------------------
# 6. High variance makes attack harder
# ---------------------------------------------------------------------------


class TestHighVarianceMakesAttackHarder:
    """threat_variance raises the effective attack threshold."""

    def _aggressive_sensation(self) -> Sensation:
        return _make_sensation(
            own_traits={
                "aggression": 0.75,  # Above base attack threshold (0.7), below shifted
                "sociability": 0.3,
                "resource_sharing": 0.3,
                "curiosity": 0.3,
                "risk_tolerance": 0.5,
                "cooperation_tendency": 0.5,
            },
            visible_agents=[_make_agent(position=(5, 5))],
            visible_tiles=[
                TileSummary(x=5, y=5, tile_type="grass", resources=[], occupants=["agent_1"])
            ],
        )

    def test_attacks_without_variance(self):
        """aggression=0.75 > default attack_threshold=0.7 → attacks with no variance."""
        strategy = BayesianStrategy()
        sensation = self._aggressive_sensation()
        reflection = _make_reflection(
            threat_level=0.0,
            threat_variance=0.0,
            combat_affordance=0.9,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "attack"

    def test_high_variance_suppresses_attack(self):
        """threat_variance=0.5 → effective_attack = 0.7 + 0.5*0.3 = 0.85.
        aggression=0.75 < 0.85 → attack suppressed.
        """
        strategy = BayesianStrategy()
        sensation = self._aggressive_sensation()
        reflection = _make_reflection(
            threat_level=0.0,
            threat_variance=0.5,
            combat_affordance=0.9,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "attack"

    def test_attack_confidence_scaled_by_entropy(self):
        """Attack confidence = confidence * 0.7 = (1.0 - entropy) * 0.7."""
        strategy = BayesianStrategy()
        sensation = self._aggressive_sensation()
        # No variance (attack fires), entropy=0.2 → confidence = 0.8 * 0.7 = 0.56
        reflection = _make_reflection(
            belief_entropy=0.2,
            threat_level=0.0,
            threat_variance=0.0,
            combat_affordance=0.9,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal == "attack"
        assert result.confidence == pytest.approx(0.56, abs=0.02)

    def test_affordance_gate_blocks_attack(self):
        """Combat affordance gate still applies (unlike ReactiveStrategy)."""
        strategy = BayesianStrategy()
        sensation = self._aggressive_sensation()
        # Combat affordance below COMBAT_GATE (0.3) → attack blocked
        reflection = _make_reflection(
            threat_level=0.0,
            threat_variance=0.0,
            combat_affordance=0.1,
        )
        result = strategy.form_intention(sensation, reflection)
        assert result.primary_goal != "attack"
