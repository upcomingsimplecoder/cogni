"""Reflection strategy variants: different ways agents evaluate their situation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.types import Reflection, Sensation

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent


class OptimisticReflection:
    """Sees the glass half full. Underestimates threats, overestimates resources.

    Biases opportunity_score upward and threat_level downward.
    """

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Evaluate with optimistic bias."""
        base = ReflectionModule()
        reflection = base.evaluate(agent, engine, sensation)

        # Bias: dampen threat, amplify opportunity
        reflection.threat_level = max(0.0, reflection.threat_level * 0.6)
        reflection.opportunity_score = min(1.0, reflection.opportunity_score * 1.4)

        # --- Affordance overrides: optimistic perception ---
        agent_count = len(sensation.visible_agents)

        # Visible agents are potential friends
        if agent_count > 0:
            reflection.sharing_affordance = min(
                1.0, reflection.sharing_affordance + agent_count * 0.15
            )
            reflection.social_affordance = min(1.0, reflection.social_affordance + 0.2)

        # Good health = combat confidence
        own_health = sensation.own_needs.get("health", 100)
        if own_health > 70:
            reflection.combat_affordance = min(1.0, reflection.combat_affordance + 0.2)

        # Needs feel manageable
        reflection.urgency_modifier = -0.15

        # Everything is explorable!
        reflection.explore_affordance = min(1.0, reflection.explore_affordance + 0.2)

        # Easy to rest — "it'll be fine"
        reflection.rest_affordance = min(1.0, reflection.rest_affordance + 0.15)

        return reflection


class PessimisticReflection:
    """Sees danger everywhere. Overestimates threats, underestimates resources.

    Biases threat_level upward and opportunity_score downward.
    """

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Evaluate with pessimistic bias."""
        base = ReflectionModule()
        reflection = base.evaluate(agent, engine, sensation)

        # Bias: amplify threat, dampen opportunity
        reflection.threat_level = min(1.0, reflection.threat_level * 1.5)
        reflection.opportunity_score = max(0.0, reflection.opportunity_score * 0.6)

        # --- Affordance overrides: cautious perception ---
        # Agents who attacked recently are perceived as hostile
        hostile_count = sum(1 for a in sensation.visible_agents if a.last_action == "attack")
        if hostile_count > 0:
            reflection.sharing_affordance *= max(0.1, 1.0 - hostile_count * 0.3)
            reflection.social_affordance *= max(0.1, 1.0 - hostile_count * 0.4)

        # Low inventory triggers hoarding instinct
        inventory_size = sum(sensation.own_inventory.values())
        if inventory_size < 2:
            reflection.sharing_affordance *= 0.5

        # Any perceived threat suppresses rest (can't relax when anxious)
        if reflection.threat_level > 0.2:
            reflection.rest_affordance *= 0.5

        # Unknown territory is dangerous
        reflection.explore_affordance *= 0.5

        # Needs feel more pressing
        reflection.urgency_modifier = 0.15

        return reflection


class AdaptiveEvaluation:
    """Dynamically switches between pessimistic and optimistic evaluation.

    Tracks rolling average of threat levels over the last 20 evaluations.
    When average threat > 0.5: uses pessimistic evaluation (cautious mode)
    When average threat <= 0.5: uses optimistic evaluation (confident mode)
    """

    def __init__(self, window_size: int = 20):
        self._threat_history: list[float] = []
        self._window_size = window_size

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Evaluate with adaptive pessimistic/optimistic bias based on threat history."""
        # Get base evaluation to measure current threat
        base = ReflectionModule()
        base_reflection = base.evaluate(agent, engine, sensation)

        # Update threat history
        self._threat_history.append(base_reflection.threat_level)
        if len(self._threat_history) > self._window_size:
            self._threat_history.pop(0)

        # Compute rolling average
        avg_threat = sum(self._threat_history) / len(self._threat_history)

        # Switch evaluation strategy based on rolling average
        if avg_threat > 0.5:
            # High average threat: use cautious/pessimistic evaluation
            pessimistic = PessimisticReflection()
            return pessimistic.evaluate(agent, engine, sensation)
        else:
            # Low average threat: use optimistic evaluation
            optimistic = OptimisticReflection()
            return optimistic.evaluate(agent, engine, sensation)


class SocialReflection:
    """Evaluates situations primarily through social lens.

    Weights interactions heavily in evaluation. Boosts threat if recent negative
    interactions, boosts opportunity if allies are visible.
    """

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Evaluate with social focus."""
        base = ReflectionModule()
        reflection = base.evaluate(agent, engine, sensation)

        # Boost threat if recent negative interactions
        negative_count = sum(
            1 for i in reflection.recent_interaction_outcomes if not i.was_positive
        )
        reflection.threat_level = min(1.0, reflection.threat_level + negative_count * 0.15)

        # Boost opportunity if allies visible
        social_mem = engine.registry.get_memory(agent.agent_id)
        if social_mem:
            _, social = social_mem
            for vis_agent in sensation.visible_agents:
                rel = social.get(vis_agent.agent_id)
                if rel and rel.trust > 0.7:
                    reflection.opportunity_score = min(1.0, reflection.opportunity_score + 0.2)
                    break  # Only boost once per ally

        # --- Affordance overrides: trust-weighted perception ---
        # Compute average trust of visible agents
        trust_values = []
        social_mem_data = engine.registry.get_memory(agent.agent_id)
        if social_mem_data:
            _, social_data = social_mem_data
            for vis_agent in sensation.visible_agents:
                rel = social_data.get(vis_agent.agent_id)
                if rel:
                    trust_values.append(rel.trust)
                else:
                    trust_values.append(0.3)  # unknown = mild distrust

        avg_trust = sum(trust_values) / len(trust_values) if trust_values else 0.3

        if sensation.visible_agents:
            # High trust amplifies social affordances
            reflection.sharing_affordance = max(
                0.0, min(1.0, reflection.sharing_affordance * (0.5 + avg_trust))
            )
            reflection.social_affordance = max(
                0.0, min(1.0, reflection.social_affordance * (0.5 + avg_trust * 1.2))
            )

            # Low trust makes combat look necessary (defensive)
            if avg_trust < 0.3:
                reflection.combat_affordance = min(1.0, reflection.combat_affordance + 0.2)

            # Safety in numbers (if trusted)
            if len(sensation.visible_agents) >= 2 and avg_trust > 0.5:
                reflection.rest_affordance = min(1.0, reflection.rest_affordance + 0.25)

            # Group support reduces urgency
            if avg_trust > 0.6:
                reflection.urgency_modifier = -0.1
            elif avg_trust < 0.2:
                reflection.urgency_modifier = 0.1
        else:
            # No agents visible — go find people
            reflection.explore_affordance = min(1.0, reflection.explore_affordance + 0.2)
            reflection.social_affordance = 0.0
            reflection.sharing_affordance = 0.0

        return reflection
