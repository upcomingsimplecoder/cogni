"""Affective decision strategy with valence-shifted thresholds.

Cognitive model: Emotion-modulated decision-making.
Reads emotional_valence and regulation_level from AffectiveEvaluation's
reflection output to shift thresholds and scale confidence.

Key differences from PersonalityStrategy:
- All affordance gates apply (unlike ReactiveStrategy)
- Negative valence lowers flee threshold (flee sooner when negative)
- Negative valence raises attack threshold (harder to attack when negative)
- Positive valence lowers share/socialize thresholds
- confidence = max(0.15, 0.5 + regulation * 0.5) — depleted = uncertain
- Gracefully handles missing affective fields via getattr with defaults
"""

from __future__ import annotations

from cogniarch.awareness.types import Intention, Reflection, Sensation
from cogniarch.cognition.strategies.personality import (
    NEED_TO_ITEM,
    NEED_TO_RESOURCE,
    PersonalityStrategy,
)


class AffectiveStrategy(PersonalityStrategy):
    """Affective agent: emotions shift decision thresholds and commitment.

    Affordance gates remain active. Threshold shifts based on emotional
    valence read from Reflection. Confidence scales with regulation capacity.
    """

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with valence-shifted thresholds and regulation-scaled confidence."""
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Read affective metadata — None when architecture is non-affective
        _valence = getattr(reflection, "emotional_valence", None)
        valence: float = _valence if _valence is not None else 0.0
        _regulation = getattr(reflection, "regulation_level", None)
        regulation: float = _regulation if _regulation is not None else 1.0

        # Confidence from regulation capacity: depleted regulation → more uncertain
        confidence = max(0.15, 0.5 + regulation * 0.5)

        # Risk tolerance (same as base)
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)  # range: 10-30
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Valence-shifted flee threshold: negative valence → flee sooner
        effective_flee = self.thresholds.flee_threat + (risk_tol - 0.5) * 0.3
        if valence < 0:
            effective_flee -= abs(valence) * 0.2

        # Valence-shifted attack threshold: negative valence → harder to attack
        effective_attack = self.thresholds.attack_aggression
        if valence < 0:
            effective_attack += abs(valence) * 0.15

        # Valence-shifted share threshold: positive valence → easier to share,
        # negative valence → harder to share
        effective_share = self.thresholds.share_generosity
        if valence > 0:
            effective_share -= valence * 0.15
        elif valence < 0:
            effective_share += abs(valence) * 0.1

        # Valence-shifted socialize threshold: positive valence → easier to socialize
        effective_socialize = self.thresholds.socialize_threshold
        if valence > 0:
            effective_socialize -= valence * 0.1

        # === PRIORITY CHAIN ===

        # Priority 0: Flee on severe or valence-amplified threat
        threat = reflection.threat_level
        if threat > effective_flee:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, confidence * (0.6 + threat * 0.3)),
            )

        # Priority 1: Urgent needs
        survival_needs = {k: v for k, v in needs.items() if k in ("hunger", "thirst", "energy")}
        urgent_needs = {k: v for k, v in survival_needs.items() if v < effective_urgency}

        if urgent_needs:
            most_urgent = min(urgent_needs, key=lambda k: urgent_needs[k])

            # Try inventory first
            item_needed = NEED_TO_ITEM.get(most_urgent)
            if item_needed and sensation.own_inventory.get(item_needed, 0) > 0:
                return Intention(
                    primary_goal=f"consume_{most_urgent}",
                    planned_actions=["eat_or_drink"],
                    confidence=min(0.9, confidence + 0.3),  # High need → higher commitment
                )

            # Find resource
            resource_kind = NEED_TO_RESOURCE.get(most_urgent)
            if resource_kind:
                target_pos: tuple[int, int] | None = self._find_nearest_resource(
                    sensation, resource_kind
                )
                if target_pos is not None:
                    dist = abs(target_pos[0] - sensation.own_position[0]) + abs(
                        target_pos[1] - sensation.own_position[1]
                    )
                    at_resource = dist <= 1
                    base_conf = 0.8 if at_resource else 0.6
                    return Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=min(base_conf, confidence + 0.1),
                    )

        # Priority 2: Rest if energy critically low — gated by rest affordance
        energy = needs.get("energy", 100)
        if energy < max(10, urgency_threshold * 0.5):
            if reflection.rest_affordance > self.REST_GATE:
                return Intention(
                    primary_goal="rest",
                    planned_actions=["rest"],
                    confidence=min(0.9, confidence + 0.2),
                )
            # Survival override: rest even if unsafe when nearly dead
            if energy < 10:
                return Intention(
                    primary_goal="rest",
                    planned_actions=["rest"],
                    confidence=0.95,
                )

        # Priority 3: Agent interactions — all affordance gates apply
        aggression_val = traits.get("aggression", 0.5)
        sociability = traits.get("sociability", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        visible_agents = sensation.visible_agents

        if visible_agents:
            # Attack: affordance gate + valence-raised trait gate
            if (
                reflection.combat_affordance > self.COMBAT_GATE
                and aggression_val > effective_attack
                and self._any_agent_on_same_tile(sensation)
            ):
                target = self._agent_on_same_tile(sensation)
                if target:
                    return Intention(
                        primary_goal="attack",
                        target_agent_id=target.agent_id,
                        target_position=target.position,
                        planned_actions=["attack_target"],
                        confidence=confidence * 0.7,
                    )

            # Approach + threaten: combat affordance + moderate aggression
            if reflection.combat_affordance > self.COMBAT_GATE and aggression_val > 0.5:
                nearest = self._nearest_agent(sensation)
                if nearest:
                    return Intention(
                        primary_goal="approach_threaten",
                        target_agent_id=nearest.agent_id,
                        target_position=nearest.position,
                        planned_actions=["move_toward_agent", "threaten"],
                        confidence=confidence * 0.6,
                    )

            # Share: affordance gate + valence-shifted trait gate
            sharing = traits.get("resource_sharing", 0.5)
            effective_sharing = sharing * coop
            if (
                reflection.sharing_affordance > self.SHARING_GATE
                and effective_sharing > effective_share
                and sensation.own_inventory
            ):
                for agent_sum in visible_agents:
                    dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                        agent_sum.position[1] - sensation.own_position[1]
                    )
                    if dist <= 1 and (
                        agent_sum.apparent_health in ("injured", "critical")
                        or effective_sharing > 0.6
                    ):
                        return Intention(
                            primary_goal="share_resources",
                            target_agent_id=agent_sum.agent_id,
                            target_position=agent_sum.position,
                            planned_actions=["give_item"],
                            confidence=confidence * 0.7,
                        )

            # Socialize: affordance gate + valence-shifted trait gate (only if NOT adjacent)
            effective_sociability = sociability * max(0.3, coop)
            if (
                reflection.social_affordance > self.SOCIAL_GATE
                and effective_sociability > effective_socialize
            ):
                nearest = self._nearest_agent(sensation)
                if nearest:
                    dist = abs(nearest.position[0] - sensation.own_position[0]) + abs(
                        nearest.position[1] - sensation.own_position[1]
                    )
                    if dist > 1:
                        return Intention(
                            primary_goal="socialize",
                            target_agent_id=nearest.agent_id,
                            target_position=nearest.position,
                            planned_actions=["move_toward_agent", "communicate"],
                            confidence=confidence * 0.6,
                        )

        # Priority 4: Gather from adjacent tiles
        for tile in sensation.visible_tiles:
            tx, ty = tile.x, tile.y
            dist = abs(tx - sensation.own_position[0]) + abs(ty - sensation.own_position[1])
            if dist <= 1 and tile.resources:
                kind, qty = tile.resources[0]
                if qty > 0:
                    return Intention(
                        primary_goal="gather_opportunistic",
                        target_position=(tx, ty),
                        planned_actions=["gather"],
                        confidence=confidence * 0.5,
                    )

        # Priority 5: Explore — affordance gate + curiosity gate
        curiosity = traits.get("curiosity", 0.5)
        opportunity = reflection.opportunity_score
        needs_declining = (
            any(v == "declining" for v in reflection.need_trends.values())
            if reflection.need_trends
            else False
        )
        effective_curiosity = curiosity + opportunity * 0.2

        if (
            reflection.explore_affordance > self.EXPLORE_GATE
            and effective_curiosity > self.thresholds.explore_curiosity
        ) or needs_declining:
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=confidence * 0.5,
            )

        # Default: explore if energy allows, otherwise rest
        if needs.get("energy", 100) > 30:
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=confidence * 0.3,
            )
        if needs.get("energy", 100) < 50:
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=confidence * 0.4,
            )
        return Intention(primary_goal="wait", planned_actions=["wait"], confidence=confidence * 0.2)
