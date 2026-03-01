"""Tests for situational affordance computation in the Reflection pipeline."""

from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.reflection_variants import (
    OptimisticReflection,
    PessimisticReflection,
)
from cogniarch.awareness.types import (
    AgentSummary,
    Reflection,
    Sensation,
    TileSummary,
)


def _make_sensation(
    *,
    visible_agents=None,
    own_needs=None,
    own_inventory=None,
    own_position=(5, 5),
    visible_tiles=None,
    own_traits=None,
    tick=10,
):
    return Sensation(
        tick=tick,
        own_needs=own_needs or {"health": 100, "hunger": 80, "thirst": 80, "energy": 80},
        own_position=own_position,
        own_inventory=own_inventory or {},
        visible_tiles=visible_tiles or [TileSummary(x=5, y=5, tile_type="grass", resources=[])],
        visible_agents=visible_agents or [],
        own_traits=own_traits or {},
    )


def _make_agent(agent_id="a1", position=(6, 5), health="healthy", last_action=""):
    return AgentSummary(
        agent_id=agent_id,
        position=position,
        apparent_health=health,
        is_carrying_items=False,
        last_action=last_action,
    )


def _base_affordances(sensation):
    """Compute affordances using base ReflectionModule."""
    ref = Reflection(
        last_action_succeeded=True,
        need_trends={
            "hunger": "stable",
            "thirst": "stable",
            "energy": "stable",
            "health": "stable",
        },
    )
    ReflectionModule()._compute_affordances(sensation, ref)
    return ref


# --- Base affordance computation tests ---


class TestBaseAffordances:
    def test_no_agents_zeroes_social_affordances(self):
        ref = _base_affordances(_make_sensation(visible_agents=[]))
        assert ref.combat_affordance == 0.0
        assert ref.sharing_affordance == 0.0
        assert ref.social_affordance == 0.0

    def test_agents_present_gives_nonzero_social(self):
        agents = [_make_agent("a1", (6, 5)), _make_agent("a2", (4, 5))]
        ref = _base_affordances(_make_sensation(visible_agents=agents))
        assert ref.combat_affordance > 0.0
        assert ref.social_affordance > 0.0

    def test_sharing_requires_inventory(self):
        agents = [_make_agent()]
        ref = _base_affordances(_make_sensation(visible_agents=agents, own_inventory={}))
        assert ref.sharing_affordance == 0.0

    def test_sharing_scales_with_inventory(self):
        agents = [_make_agent(position=(5, 6))]  # adjacent
        ref_low = _base_affordances(
            _make_sensation(visible_agents=agents, own_inventory={"berries": 1})
        )
        ref_high = _base_affordances(
            _make_sensation(visible_agents=agents, own_inventory={"berries": 5})
        )
        assert ref_high.sharing_affordance > ref_low.sharing_affordance

    def test_combat_decreases_when_outnumbered(self):
        one_agent = [_make_agent()]
        four_agents = [_make_agent(f"a{i}", (5 + i, 5)) for i in range(4)]
        ref_one = _base_affordances(_make_sensation(visible_agents=one_agent))
        ref_four = _base_affordances(_make_sensation(visible_agents=four_agents))
        assert ref_one.combat_affordance > ref_four.combat_affordance

    def test_rest_inversely_related_to_threat(self):
        # High threat scenario: low health, many agents
        ref_safe = _base_affordances(
            _make_sensation(
                own_needs={"health": 100, "hunger": 80, "thirst": 80, "energy": 50},
            )
        )
        ref_danger = Reflection(
            last_action_succeeded=True,
            need_trends={
                "hunger": "stable",
                "thirst": "stable",
                "energy": "stable",
                "health": "stable",
            },
            threat_level=0.8,
        )
        ReflectionModule()._compute_affordances(
            _make_sensation(own_needs={"health": 100, "hunger": 80, "thirst": 80, "energy": 50}),
            ref_danger,
        )
        assert ref_safe.rest_affordance > ref_danger.rest_affordance

    def test_rest_scales_with_fatigue(self):
        ref_rested = _base_affordances(
            _make_sensation(
                own_needs={"health": 100, "hunger": 80, "thirst": 80, "energy": 90},
            )
        )
        ref_tired = _base_affordances(
            _make_sensation(
                own_needs={"health": 100, "hunger": 80, "thirst": 80, "energy": 20},
            )
        )
        assert ref_tired.rest_affordance > ref_rested.rest_affordance

    def test_explore_inversely_related_to_threat(self):
        ref_safe = Reflection(
            last_action_succeeded=True,
            need_trends={},
            threat_level=0.0,
            opportunity_score=0.5,
        )
        ref_danger = Reflection(
            last_action_succeeded=True,
            need_trends={},
            threat_level=0.8,
            opportunity_score=0.5,
        )
        sens = _make_sensation()
        ReflectionModule()._compute_affordances(sens, ref_safe)
        ReflectionModule()._compute_affordances(sens, ref_danger)
        assert ref_safe.explore_affordance > ref_danger.explore_affordance

    def test_urgency_modifier_neutral_for_base(self):
        ref = _base_affordances(_make_sensation())
        assert ref.urgency_modifier == 0.0


# --- Architecture variant tests ---


class _MockEngine:
    class state:
        history = []

    class registry:
        @staticmethod
        def get_memory(agent_id):
            return None


class _MockAgent:
    def __init__(self, agent_id="test_agent"):
        self.agent_id = agent_id


class TestArchitectureAffordances:
    def _evaluate(self, evaluator_cls, sensation):
        agent = _MockAgent()
        engine = _MockEngine()
        return evaluator_cls().evaluate(agent, engine, sensation)

    def test_pessimistic_suppresses_explore(self):
        sens = _make_sensation(visible_agents=[_make_agent()])
        base_ref = self._evaluate(ReflectionModule, sens)
        pess_ref = self._evaluate(PessimisticReflection, sens)
        assert pess_ref.explore_affordance < base_ref.explore_affordance

    def test_pessimistic_hoarding_suppresses_sharing(self):
        """Low inventory + pessimistic → suppressed sharing (0.5x multiplier)."""
        sens = _make_sensation(
            visible_agents=[_make_agent(position=(5, 6))],
            own_inventory={"berries": 1},
        )
        base_ref = self._evaluate(ReflectionModule, sens)
        pess_ref = self._evaluate(PessimisticReflection, sens)
        # Softened from *= 0.3 to *= 0.5: still well below base, but not as extreme
        assert pess_ref.sharing_affordance < base_ref.sharing_affordance * 0.6

    def test_optimistic_boosts_social(self):
        sens = _make_sensation(visible_agents=[_make_agent(), _make_agent("a2", (4, 5))])
        base_ref = self._evaluate(ReflectionModule, sens)
        opt_ref = self._evaluate(OptimisticReflection, sens)
        assert opt_ref.social_affordance > base_ref.social_affordance

    def test_optimistic_negative_urgency(self):
        sens = _make_sensation()
        ref = self._evaluate(OptimisticReflection, sens)
        assert ref.urgency_modifier < 0  # needs feel less pressing

    def test_pessimistic_positive_urgency(self):
        sens = _make_sensation()
        ref = self._evaluate(PessimisticReflection, sens)
        assert ref.urgency_modifier > 0  # needs feel more pressing
