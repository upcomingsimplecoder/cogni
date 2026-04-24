"""Deliberation strategies: System 1/System 2 dual-process thinking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cogniarch.awareness.types import Reflection, Sensation

if TYPE_CHECKING:
    from cogniarch.agents.registry import AgentRegistry
    from cogniarch.simulation.entities import Agent


class NullDeliberation:
    """No deliberation (System 1 only).

    Always returns the input reflection unchanged. Fast, reactive decisions.
    """

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Never escalate — pure System 1."""
        return False

    def deliberate(self, agent: Agent, sensation: Sensation, reflection: Reflection) -> Reflection:
        """Return reflection as-is."""
        return reflection


class ThresholdDeliberation:
    """System 1/System 2 dual-process model.

    System 1: Fast, uses current reflection as-is
    System 2: Slow, re-evaluates with deeper analysis when:
      - Threat is high (> threat_threshold)
      - Multiple needs are critical
      - Novel situation (unfamiliar agents)
    """

    def __init__(
        self,
        threat_threshold: float = 0.7,
        critical_need_threshold: float = 20.0,
        registry: AgentRegistry | None = None,
    ):
        self.threat_threshold = threat_threshold
        self.critical_need_threshold = critical_need_threshold
        self.registry = registry

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Determine if System 2 should activate."""
        # High threat triggers deliberation
        if reflection.threat_level > self.threat_threshold:
            return True

        # Multiple critical needs trigger deliberation
        critical_needs = sum(
            1 for v in sensation.own_needs.values() if v < self.critical_need_threshold
        )
        return critical_needs >= 2

    def deliberate(self, agent: Agent, sensation: Sensation, reflection: Reflection) -> Reflection:
        """Deeper analysis: considers memory, social context, multi-step consequences."""
        # Re-evaluate with broader context
        refined = Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            recent_interaction_outcomes=reflection.recent_interaction_outcomes,
            threat_level=self._refined_threat(agent, sensation, reflection),
            opportunity_score=self._refined_opportunity(agent, sensation, reflection),
            # Preserve affordances computed by architecture evaluation
            combat_affordance=reflection.combat_affordance,
            sharing_affordance=reflection.sharing_affordance,
            social_affordance=reflection.social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=reflection.explore_affordance,
            urgency_modifier=reflection.urgency_modifier,
        )
        return refined

    def _refined_threat(self, agent: Agent, sensation: Sensation, reflection: Reflection) -> float:
        """Cross-reference social memory with visible agents.

        Reduces threat for known allies, increases for known enemies.
        """
        threat = reflection.threat_level

        # Cross-reference social memory with visible agents
        if self.registry is not None and agent.profile is not None:
            memory_tuple = self.registry.get_memory(agent.profile.agent_id)
            if memory_tuple is not None:
                _, social_memory = memory_tuple

                for visible_agent in sensation.visible_agents:
                    relationship = social_memory.get(visible_agent.agent_id)
                    if relationship is not None:
                        # Known allies reduce threat
                        if relationship.trust > 0.7:
                            threat -= 0.1
                        # Known enemies increase threat
                        elif relationship.trust < 0.3:
                            threat += 0.15
                            # Extra threat boost for attackers
                            if relationship.was_attacked_by:
                                threat += 0.1

        return max(0.0, min(1.0, threat))

    def _refined_opportunity(
        self,
        agent: Agent,
        sensation: Sensation,
        reflection: Reflection,
    ) -> float:
        """Factor in inventory, nearby allies, resource locations from memory.

        Boosts opportunity if:
        - Agent has inventory space
        - Visible allies nearby (potential for cooperation)
        - Resources on visible tiles
        """
        opportunity = reflection.opportunity_score

        # Boost if inventory has space
        inventory_size = sum(sensation.own_inventory.values())
        if inventory_size < 5:  # Assuming max inventory ~5-10
            opportunity = min(1.0, opportunity + 0.1)

        # Boost if visible agents with good apparent health (potential allies)
        healthy_agents = sum(1 for a in sensation.visible_agents if a.apparent_health == "healthy")
        if healthy_agents > 0:
            opportunity = min(1.0, opportunity + 0.1)

        return max(0.0, min(1.0, opportunity))


class ConsensusDeliberation:
    """Social consensus deliberation: models other agents' likely reactions.

    When a registry is provided, cross-references social memory to adjust
    threat/opportunity based on known relationships (allies reduce threat,
    enemies increase it). Without a registry, falls back to visibility-based
    heuristics (group size, agent health).

    Used by the 'social' cognitive architecture.
    """

    def __init__(self, social_threshold: float = 0.5, registry: AgentRegistry | None = None):
        self.social_threshold = social_threshold
        self.registry = registry

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Escalate if other agents are visible."""
        return len(sensation.visible_agents) > 0

    def deliberate(self, agent: Agent, sensation: Sensation, reflection: Reflection) -> Reflection:
        """Consider social implications before acting.

        Cross-references social memory with visible agents when registry
        is available. Reduces threat for known allies, increases for enemies.
        Falls back to visibility heuristics otherwise.
        """
        threat = reflection.threat_level
        opportunity = reflection.opportunity_score

        # --- Social memory integration (when registry available) ---
        if self.registry is not None and agent.profile is not None:
            memory_tuple = self.registry.get_memory(agent.profile.agent_id)
            if memory_tuple is not None:
                _, social_memory = memory_tuple

                for visible_agent in sensation.visible_agents:
                    relationship = social_memory.get(visible_agent.agent_id)
                    if relationship is not None:
                        # Known allies reduce threat
                        if relationship.trust > 0.7:
                            threat -= 0.1
                            opportunity = min(1.0, opportunity + 0.05)
                        # Known enemies increase threat
                        elif relationship.trust < 0.3:
                            threat += 0.15
                            if relationship.was_attacked_by:
                                threat += 0.1

        # --- Visibility-based heuristics (always applied) ---
        # Multiple visible agents increase social complexity
        if len(sensation.visible_agents) >= 2:
            threat = min(1.0, threat + 0.1)

        # Injured agents nearby reduce threat (less competition)
        injured_count = sum(
            1 for a in sensation.visible_agents if a.apparent_health in ("injured", "critical")
        )
        if injured_count > 0:
            threat = max(0.0, threat - 0.15)

        # Healthy visible agents boost opportunity (cooperation potential)
        healthy_count = sum(
            1 for a in sensation.visible_agents if a.apparent_health == "healthy"
        )
        if healthy_count > 0:
            opportunity = min(1.0, opportunity + 0.1)

        threat = max(0.0, min(1.0, threat))
        opportunity = max(0.0, min(1.0, opportunity))

        refined = Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            recent_interaction_outcomes=reflection.recent_interaction_outcomes,
            threat_level=threat,
            opportunity_score=opportunity,
            # Preserve affordances computed by architecture evaluation
            combat_affordance=reflection.combat_affordance,
            sharing_affordance=reflection.sharing_affordance,
            social_affordance=reflection.social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=reflection.explore_affordance,
            urgency_modifier=reflection.urgency_modifier,
        )
        return refined


class UncertaintyDeliberation:
    """Escalates to System 2 when belief uncertainty is high.

    Triggers deeper analysis when the agent is too uncertain to rely on
    fast System 1 decisions. System 2 dampens uncertainty-amplified
    threat/opportunity and boosts exploration.

    Used by the 'bayesian' cognitive architecture.
    """

    def __init__(
        self,
        entropy_threshold: float = 0.7,
        variance_threshold: float = 0.15,
        registry: AgentRegistry | None = None,
    ):
        self.entropy_threshold = entropy_threshold
        self.variance_threshold = variance_threshold
        self.registry = registry

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Escalate when belief entropy or threat variance exceeds threshold."""
        entropy = getattr(reflection, "belief_entropy", None)
        variance = getattr(reflection, "threat_variance", None)
        if entropy is not None and entropy > self.entropy_threshold:
            return True
        if variance is not None and variance > self.variance_threshold:
            return True
        return False

    def deliberate(
        self, agent: Agent, sensation: Sensation, reflection: Reflection
    ) -> Reflection:
        """Dampen uncertainty-amplified signals, boost exploration.

        Cross-references social memory when registry is available:
        known allies reduce threat further.
        """
        # Cross-reference social memory if available — compute adjustment first
        ally_threat_reduction = 0.0
        if self.registry is not None and agent.profile is not None:
            memory_tuple = self.registry.get_memory(agent.profile.agent_id)
            if memory_tuple is not None:
                _, social_memory = memory_tuple
                for visible_agent in sensation.visible_agents:
                    relationship = social_memory.get(visible_agent.agent_id)
                    if relationship is not None and relationship.trust > 0.7:
                        ally_threat_reduction += 0.1

        refined = Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            recent_interaction_outcomes=reflection.recent_interaction_outcomes,
            threat_level=max(0.0, reflection.threat_level * 0.8 - ally_threat_reduction),
            opportunity_score=reflection.opportunity_score,
            combat_affordance=reflection.combat_affordance * 0.85,
            sharing_affordance=reflection.sharing_affordance,
            social_affordance=reflection.social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=min(1.0, reflection.explore_affordance + 0.1),
            urgency_modifier=reflection.urgency_modifier,
            belief_entropy=getattr(reflection, "belief_entropy", None),
            threat_variance=getattr(reflection, "threat_variance", None),
        )

        return refined


class EmotionalRegulation:
    """Deliberation triggered by depleted regulation + high emotional intensity.

    Escalates to System 2 only when BOTH conditions are met:
    - regulation_level < regulation_threshold (depleted)
    - |emotional_valence| > intensity_threshold (high emotion)

    System 2 spends regulation capacity to dampen emotions ("count to ten").
    When regulation is exhausted, emotions run unchecked and amplify behavior.

    Used by the 'affective' cognitive architecture.
    """

    def __init__(
        self,
        intensity_threshold: float = 0.3,
        regulation_threshold: float = 0.5,
        regulation_cost: float = 0.1,
        registry: AgentRegistry | None = None,
    ):
        self.intensity_threshold = intensity_threshold
        self.regulation_threshold = regulation_threshold
        self.regulation_cost = regulation_cost
        self.registry = registry

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        """Escalate when regulation is depleted AND emotional intensity is high."""
        regulation = getattr(reflection, "regulation_level", None)
        valence = getattr(reflection, "emotional_valence", None)

        if regulation is None or valence is None:
            return False

        return (
            regulation < self.regulation_threshold
            and abs(valence) > self.intensity_threshold
        )

    def deliberate(
        self, agent: Agent, sensation: Sensation, reflection: Reflection
    ) -> Reflection:
        """Spend regulation to dampen emotions, or amplify if exhausted."""
        _regulation = getattr(reflection, "regulation_level", None)
        regulation: float = _regulation if _regulation is not None else 1.0
        _valence = getattr(reflection, "emotional_valence", None)
        valence: float = _valence if _valence is not None else 0.0

        threat_level = reflection.threat_level
        combat_affordance = reflection.combat_affordance
        explore_affordance = reflection.explore_affordance
        sharing_affordance = reflection.sharing_affordance

        # Track regulation after potential spend
        regulation_after = regulation

        if regulation > self.regulation_cost:
            # Can regulate: spend capacity to dampen emotional amplification
            regulation_after = regulation - self.regulation_cost
            threat_level *= 0.85
            combat_affordance *= 0.9
            explore_affordance = min(1.0, explore_affordance + 0.05)
        else:
            # Regulation exhausted — emotions run unchecked
            if valence < -0.2:
                threat_level = min(1.0, threat_level + 0.15)
            elif valence > 0.2:
                sharing_affordance = min(1.0, sharing_affordance + 0.1)

        return Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            recent_interaction_outcomes=reflection.recent_interaction_outcomes,
            threat_level=threat_level,
            opportunity_score=reflection.opportunity_score,
            combat_affordance=combat_affordance,
            sharing_affordance=sharing_affordance,
            social_affordance=reflection.social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=explore_affordance,
            urgency_modifier=reflection.urgency_modifier,
            emotional_valence=getattr(reflection, "emotional_valence", None),
            regulation_level=max(0.0, regulation_after) if _regulation is not None else None,
        )


class NormDeliberation:
    """Escalates when norm violations observed by conformist agents.

    Triggers System 2 when BOTH conditions met:
    - norm_violation_observed is True
    - norm_conformity > conformity_threshold (agent cares about norms)

    System 2: dampens social affordance (don't cooperate with violators),
    mildly boosts exploration (move away from norm-breaking area).

    Used by the 'normative' cognitive architecture.
    """

    def __init__(
        self,
        conformity_threshold: float = 0.5,
        registry: AgentRegistry | None = None,
    ):
        self.conformity_threshold = conformity_threshold
        self.registry = registry

    def should_escalate(self, sensation: Sensation, reflection: Reflection) -> bool:
        violation = getattr(reflection, "norm_violation_observed", None)
        conformity = getattr(reflection, "norm_conformity", None)

        if violation is None or conformity is None:
            return False

        return violation is True and conformity > self.conformity_threshold

    def deliberate(
        self, agent: Agent, sensation: Sensation, reflection: Reflection
    ) -> Reflection:
        """Dampen sharing (avoid violators), boost social (seek norm-followers)."""
        _conformity = getattr(reflection, "norm_conformity", None)
        conformity: float = _conformity if _conformity is not None else 0.5

        # Scale adjustments by conformity — conformist agents react more strongly
        scale = conformity

        sharing_affordance = reflection.sharing_affordance * (1 - 0.2 * scale)
        social_affordance = min(1.0, reflection.social_affordance * (1 + 0.1 * scale))
        explore_affordance = min(1.0, reflection.explore_affordance + 0.05 * scale)

        return Reflection(
            last_action_succeeded=reflection.last_action_succeeded,
            need_trends=reflection.need_trends,
            recent_interaction_outcomes=reflection.recent_interaction_outcomes,
            threat_level=reflection.threat_level,
            opportunity_score=reflection.opportunity_score,
            combat_affordance=reflection.combat_affordance,
            sharing_affordance=sharing_affordance,
            social_affordance=social_affordance,
            rest_affordance=reflection.rest_affordance,
            explore_affordance=explore_affordance,
            urgency_modifier=reflection.urgency_modifier,
            norm_conformity=getattr(reflection, "norm_conformity", None),
            norm_violation_observed=getattr(reflection, "norm_violation_observed", None),
        )
