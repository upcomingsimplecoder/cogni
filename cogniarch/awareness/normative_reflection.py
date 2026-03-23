"""NormativeEvaluation: norm-modulated EvaluationStrategy.

Wraps ReflectionModule for base computation and adds frequency-based
norm tracking via NormState.

Key behaviors:
- Lazy-creates NormState in registry on first evaluate() call
- Observes visible agents' actions → updates norm frequencies + reputation
- Boosts affordance for norm-expected action (multiplicative)
- NEVER boosts combat_affordance from norms (prevents aggression amplification)
- Sets norm_conformity and norm_violation_observed on Reflection
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.cognition.norms import NormState

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent


class NormativeEvaluation:
    """Evaluation strategy with frequency-based norm modulation.

    Implements EvaluationStrategy protocol. All per-agent state lives in
    the AgentRegistry; this object is stateless and safe to share across
    multiple agents in the same architecture.
    """

    def __init__(self) -> None:
        self._base = ReflectionModule()

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Build a Reflection with norm-modulated affordances."""
        norms = self._get_or_create_norms(agent, engine, sensation)

        # 1. Base reflection first (need it for context classification)
        base = self._base.evaluate(agent, engine, sensation)

        # 2. Classify context
        context = norms.classify_context(sensation, base)

        # 3. Observe visible agents' actions → update norms + reputation
        # Violation check uses pre-observation frequencies so that first-ever
        # sightings (no norm established yet) are never flagged as violations.
        any_violation = False
        for vis_agent in sensation.visible_agents:
            if vis_agent.last_action:
                is_viol = norms.is_violation(context, vis_agent.last_action)
                norms.observe_action(
                    context,
                    str(vis_agent.agent_id),
                    vis_agent.last_action,
                    sensation.tick,
                )
                if is_viol:
                    any_violation = True

        # 4. Update conformity pressure + decay
        norms.update_conformity(sensation)
        norms.decay()
        norms.evict_stale()

        # 5. Modulate affordances based on norm expectations
        threat_level = base.threat_level
        explore_affordance = base.explore_affordance
        sharing_affordance = base.sharing_affordance
        social_affordance = base.social_affordance
        rest_affordance = base.rest_affordance

        expected = norms.get_expected_action(context)
        if expected:
            confidence = norms.get_confidence(context)
            boost = norms.conformity_pressure * confidence * 0.4

            if expected in ("share", "give"):
                sharing_affordance = min(1.0, sharing_affordance * (1 + boost))
            elif expected in ("gather", "explore"):
                explore_affordance = min(1.0, explore_affordance * (1 + boost))
            elif expected == "flee":
                threat_level = min(1.0, threat_level * (1 + boost * 0.5))
            elif expected == "socialize":
                social_affordance = min(1.0, social_affordance * (1 + boost))
            elif expected == "rest":
                rest_affordance = min(1.0, rest_affordance * (1 + boost * 0.3))
            # "attack" norm does NOT boost combat_affordance

        # 6. Build Reflection with norm metadata
        norm_conf = norms.get_confidence(context) if expected else 0.0
        return Reflection(
            last_action_succeeded=base.last_action_succeeded,
            need_trends=base.need_trends,
            recent_interaction_outcomes=base.recent_interaction_outcomes,
            threat_level=threat_level,
            opportunity_score=base.opportunity_score,
            combat_affordance=base.combat_affordance,  # NEVER boosted by norms
            sharing_affordance=sharing_affordance,
            social_affordance=social_affordance,
            rest_affordance=rest_affordance,
            explore_affordance=explore_affordance,
            urgency_modifier=base.urgency_modifier,
            norm_conformity=norms.conformity_pressure,
            norm_violation_observed=any_violation,
            norm_expected_action=expected,
            norm_confidence=norm_conf,
        )

    def _get_or_create_norms(
        self, agent: Agent, engine: Any, sensation: Sensation
    ) -> NormState:
        """Lazy-create NormState in the registry on first call."""
        norms = engine.registry.get_cognitive_state(agent.agent_id, "normative")
        if norms is None:
            norms = NormState()
            norms.init_baselines(sensation.own_traits)
            engine.registry.register_cognitive_state(agent.agent_id, "normative", norms)
        return norms  # type: ignore[return-value]
