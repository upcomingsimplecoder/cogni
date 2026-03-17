"""Reflection module: evaluates recent experience for decision-making."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.awareness.types import InteractionOutcome, Reflection, Sensation

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent


class ReflectionModule:
    """Evaluates recent experience for a specific agent.

    Uses tick history and episodic memory to assess:
    - Did recent actions work?
    - Are needs trending well or poorly?
    - Have recent interactions been positive or negative?
    - Current threat level and opportunity score
    """

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Build a Reflection from recent history and current perception."""
        last_succeeded = self._check_last_action(engine, agent)
        need_trends = self._compute_need_trends(engine, agent)
        interactions = self._get_recent_interactions(engine, agent)
        threat = self._assess_threat(sensation)
        opportunity = self._assess_opportunity(sensation)

        reflection = Reflection(
            last_action_succeeded=last_succeeded,
            need_trends=need_trends,
            recent_interaction_outcomes=interactions,
            threat_level=threat,
            opportunity_score=opportunity,
        )
        self._compute_affordances(sensation, reflection)
        weight = getattr(engine, "config", None)
        weight = weight.emergence_affordance_weight if weight and hasattr(weight, "emergence_affordance_weight") else 1.0
        self._apply_emergence_adjustments(sensation, reflection, weight)
        return reflection

    def _check_last_action(self, engine: Any, agent: Agent) -> bool:
        """Check if the last action was successful."""
        if not engine.state.history:
            return True  # No history yet, assume ok

        last_record = engine.state.history[-1]

        # Multi-agent: look for this agent's record
        if hasattr(last_record, "agent_records"):
            for ar in last_record.agent_records:
                if ar.agent_id == agent.agent_id:
                    success: bool = ar.result.success if ar.result else True
                    return success
            return True

        # Single-agent backward compat
        if hasattr(last_record, "result") and last_record.result:
            success_compat: bool = last_record.result.success
            return success_compat
        return True

    def _compute_need_trends(self, engine: Any, agent: Agent) -> dict[str, str]:
        """Compute need trends from last 5 ticks of history.

        Returns dict mapping need name to "declining", "stable", or "improving".
        """
        trends: dict[str, str] = {}
        history = engine.state.history

        if len(history) < 2:
            return {
                "hunger": "stable",
                "thirst": "stable",
                "energy": "stable",
                "health": "stable",
            }

        # Get the last 5 records
        recent = list(history)[-5:]

        for need in ("hunger", "thirst", "energy", "health"):
            # Extract values from history
            values = []
            for record in recent:
                if hasattr(record, "agent_records"):
                    # Multi-agent record
                    for ar in record.agent_records:
                        if ar.agent_id == agent.agent_id:
                            val = ar.needs_after.get(need, 50)
                            values.append(val)
                            break
                elif hasattr(record, "agent_needs_after"):
                    # Single-agent record
                    val = record.agent_needs_after.get(need, 50)
                    values.append(val)

            if len(values) < 2:
                trends[need] = "stable"
                continue

            # Compare first half to second half
            mid = len(values) // 2
            first_avg = sum(values[:mid]) / mid if mid > 0 else values[0]
            second_avg = (
                sum(values[mid:]) / (len(values) - mid) if len(values) > mid else values[-1]
            )

            diff = second_avg - first_avg
            if diff > 2.0:
                trends[need] = "improving"
            elif diff < -2.0:
                trends[need] = "declining"
            else:
                trends[need] = "stable"

        return trends

    def _get_recent_interactions(self, engine: Any, agent: Agent) -> list[InteractionOutcome]:
        """Pull recent interaction outcomes from episodic memory."""
        if hasattr(engine, "registry"):
            memory = engine.registry.get_memory(agent.agent_id)
            if memory:
                episodic, _ = memory
                raw = episodic.recent_interactions(n=5)
                return [
                    InteractionOutcome(
                        other_agent_id=i.other_agent_id,
                        tick=i.tick,
                        was_positive=i.was_positive,
                        interaction_type=i.interaction_type,
                    )
                    for i in raw
                ]
        return []

    def _assess_threat(self, sensation: Sensation) -> float:
        """0-1 threat level based on nearby agents + own vulnerability."""
        threat = 0.0

        # Low health = vulnerable
        health = sensation.own_needs.get("health", 100)
        health_factor = 1.0 - health / 100.0
        threat += health_factor * 0.3

        # Low hunger/thirst = weakened
        hunger = sensation.own_needs.get("hunger", 100)
        thirst = sensation.own_needs.get("thirst", 100)
        if hunger < 20 or thirst < 20:
            threat += 0.2

        # Nearby agents increase threat (proportional to count)
        agent_count = len(sensation.visible_agents)
        threat += min(agent_count * 0.1, 0.4)

        # Injured nearby agents are less threatening
        injured_count = sum(
            1 for a in sensation.visible_agents if a.apparent_health in ("injured", "critical")
        )
        threat -= injured_count * 0.05

        return max(0.0, min(1.0, threat))

    def _assess_opportunity(self, sensation: Sensation) -> float:
        """0-1 opportunity score based on nearby resources."""
        resource_count = sum(qty for tile in sensation.visible_tiles for _, qty in tile.resources)
        # Diminishing returns
        return min(resource_count / 30.0, 1.0)

    def _compute_affordances(self, sensation: Sensation, reflection: Reflection) -> None:
        """Compute situational affordances from sensation signals.

        Base computation: architecture-neutral perception of what actions
        the current situation affords. Architecture variants override to
        apply perceptual biases.
        """
        agent_count = len(sensation.visible_agents)
        own_health = sensation.own_needs.get("health", 100)
        own_energy = sensation.own_needs.get("energy", 100)
        inventory_size = sum(sensation.own_inventory.values())

        # Combat: requires targets, scales with health advantage
        if agent_count > 0:
            own_health_category = 1.0  # assume healthy
            if own_health < 30:
                own_health_category = 0.3
            elif own_health < 60:
                own_health_category = 0.6

            # Count injured/critical visible agents (easier targets)
            injured_count = sum(
                1 for a in sensation.visible_agents if a.apparent_health in ("injured", "critical")
            )
            healthy_ratio = (agent_count - injured_count) / agent_count if agent_count else 1.0

            # Advantage: healthy self + injured opponents + not outnumbered
            numerical_factor = max(0.0, 1.0 - agent_count / 3.0)
            reflection.combat_affordance = max(
                0.0,
                min(
                    1.0,
                    0.3 + own_health_category * 0.3 - healthy_ratio * 0.2 + numerical_factor * 0.2,
                ),
            )
        else:
            reflection.combat_affordance = 0.0  # nobody to fight

        # Sharing: requires visible agents AND inventory
        if agent_count > 0 and inventory_size > 0:
            surplus = min(inventory_size / 5.0, 1.0)
            # Adjacent agents boost sharing affordance
            adjacent_count = sum(
                1
                for a in sensation.visible_agents
                if abs(a.position[0] - sensation.own_position[0])
                + abs(a.position[1] - sensation.own_position[1])
                <= 1
            )
            adjacency_bonus = min(adjacent_count * 0.15, 0.3)
            reflection.sharing_affordance = max(
                0.0, min(1.0, 0.2 + surplus * 0.4 + adjacency_bonus)
            )
        else:
            reflection.sharing_affordance = 0.0

        # Social: requires agents, inversely related to threat
        if agent_count > 0:
            reflection.social_affordance = max(
                0.0, min(1.0, 0.4 + agent_count * 0.1 - reflection.threat_level * 0.5)
            )
        else:
            reflection.social_affordance = 0.0

        # Rest: safe when low threat, scales with fatigue
        fatigue = 1.0 - own_energy / 100.0
        reflection.rest_affordance = max(
            0.0, min(1.0, 0.3 + fatigue * 0.4 - reflection.threat_level * 0.5)
        )

        # Explore: opportunity-driven, inversely to threat
        reflection.explore_affordance = max(
            0.0, min(1.0, 0.3 + reflection.opportunity_score * 0.3 - reflection.threat_level * 0.3)
        )

        # Urgency modifier: base is neutral (0.0)
        reflection.urgency_modifier = 0.0

    def _apply_emergence_adjustments(
        self, sensation: Sensation, reflection: Reflection, weight: float
    ) -> None:
        """Adjust affordances based on perceived emergence patterns."""
        if weight <= 0.0:
            return

        ctx = sensation.emergent_context

        if ctx.am_in_cluster:
            reflection.social_affordance = min(
                1.0, reflection.social_affordance + 0.15 * weight
            )
            reflection.rest_affordance = min(
                1.0, reflection.rest_affordance + 0.1 * weight
            )

        if ctx.am_in_foreign_territory:
            reflection.threat_level = min(
                1.0, reflection.threat_level + 0.2 * weight
            )
            reflection.explore_affordance = max(
                0.0, reflection.explore_affordance - 0.15 * weight
            )

        if ctx.am_territorial:
            reflection.combat_affordance = min(
                1.0, reflection.combat_affordance + 0.1 * weight
            )

        if ctx.am_in_sharing_network:
            reflection.sharing_affordance = min(
                1.0, reflection.sharing_affordance + 0.2 * weight
            )

        if ctx.nearby_specializations:
            reflection.opportunity_score = min(
                1.0, reflection.opportunity_score + 0.1 * weight
            )
