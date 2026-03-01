"""Architecture-specific decision strategies with cognitively distinct form_intention() logic.

Each strategy inherits from PersonalityStrategy, overriding only form_intention()
to implement a genuinely different decision procedure. express() and all helper
methods are inherited unchanged.

Cognitive models:
- ReactiveStrategy: Pure System 1 stimulus-response (Kahneman)
- CautiousStrategy: Loss aversion / Prospect Theory (Kahneman & Tversky)
- OptimisticStrategy: Approach motivation / optimism bias (Carver & Scheier)
- SocialPriorityStrategy: Reciprocal altruism (Trivers)
- DualProcessStrategy: System 1/System 2 mode-switching (Kahneman)
- MetacognitiveMonitorStrategy: Self-monitoring and self-efficacy (Nelson & Narens)
- AdaptiveResponseStrategy: Habituation and Weber-Fechner (Rescorla-Wagner)
"""

from __future__ import annotations

import math

from cogniarch.awareness.types import Intention, Reflection, Sensation
from cogniarch.cognition.strategies.personality import (
    NEED_TO_ITEM,
    NEED_TO_RESOURCE,
    PersonalityStrategy,
)
from cogniarch.cognition.thresholds import DecisionThresholds


class ReactiveStrategy(PersonalityStrategy):
    """Pure System 1 stimulus-response with no affordance gates.

    Cognitive model: Impulsive, trait-driven behavior. No affordance gates
    filter actions — trait values alone determine what happens. This creates
    stereotypical "reactive" behavior where agents always act on their traits.

    Key differences from PersonalityStrategy:
    - No affordance gates (combat_affordance, rest_affordance, etc.)
    - Actions selected purely by trait strength
    - Deterministic tie-breaking among competing actions
    - Lower flee threshold (more easily startled)
    """

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention based purely on trait values, ignoring affordance gates."""
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Risk tolerance shifts urgency thresholds (same as base)
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)  # range: 10-30
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Priority 0: Flee check (NO risk_tolerance modulation — pure threshold)
        threat = reflection.threat_level
        if threat > self.thresholds.flee_threat:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )

        # Priority 1: Urgent needs (same as base)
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
                    confidence=0.9,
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
                    return Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )

        # Priority 2: Rest if energy critically low (NO affordance gate)
        energy = needs.get("energy", 100)
        if energy < max(10, urgency_threshold * 0.5):
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.9,
            )

        # Priority 3: Trait-weighted action selection (NO AFFORDANCE GATES)
        aggression_val = traits.get("aggression", 0.5)
        sociability = traits.get("sociability", 0.5)
        resource_sharing = traits.get("resource_sharing", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        curiosity = traits.get("curiosity", 0.5)
        visible_agents = sensation.visible_agents

        # Compute scores for each action type
        attack_score = 0.0
        share_score = 0.0
        social_score = 0.0
        explore_score = curiosity  # Always available

        if visible_agents:
            # Attack: trait check + on same tile
            if aggression_val > self.thresholds.attack_aggression and self._any_agent_on_same_tile(
                sensation
            ):
                attack_score = aggression_val

            # Share: trait check + has inventory + visible agents + adjacent injured/critical
            if (
                resource_sharing * coop
            ) > self.thresholds.share_generosity and sensation.own_inventory:
                for agent_sum in visible_agents:
                    dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                        agent_sum.position[1] - sensation.own_position[1]
                    )
                    if dist <= 1 and (
                        agent_sum.apparent_health in ("injured", "critical")
                        or (resource_sharing * coop) > 0.6
                    ):
                        share_score = resource_sharing * coop
                        break

            # Socialize: trait check + visible agents
            effective_sociability = sociability * max(0.3, coop)
            if effective_sociability > self.thresholds.socialize_threshold:
                social_score = effective_sociability

        # Pick highest scoring action (deterministic tie-break: attack > share > social > explore)
        if attack_score > 0 and attack_score >= max(share_score, social_score, explore_score):
            target = self._agent_on_same_tile(sensation)
            if target:
                return Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.7,
                )

        if share_score > 0 and share_score >= max(social_score, explore_score):
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1 and (
                    agent_sum.apparent_health in ("injured", "critical")
                    or (resource_sharing * coop) > 0.6
                ):
                    return Intention(
                        primary_goal="share_resources",
                        target_agent_id=agent_sum.agent_id,
                        target_position=agent_sum.position,
                        planned_actions=["give_item"],
                        confidence=0.7,
                    )

        if social_score > 0 and social_score >= explore_score:
            nearest = self._nearest_agent(sensation)
            if nearest:
                return Intention(
                    primary_goal="socialize",
                    target_agent_id=nearest.agent_id,
                    target_position=nearest.position,
                    planned_actions=["move_toward_agent", "communicate"],
                    confidence=0.6,
                )

        # Explore wins if curiosity is high enough
        if explore_score > self.thresholds.explore_curiosity:
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.5,
            )

        # Priority 4: Gather whatever is around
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
                        confidence=0.5,
                    )

        # Default: explore if energy allows, otherwise rest or wait
        if needs.get("energy", 100) > 30:
            return Intention(
                primary_goal="explore", planned_actions=["move_explore"], confidence=0.3
            )
        if needs.get("energy", 100) < 50:
            return Intention(primary_goal="rest", planned_actions=["rest"], confidence=0.4)
        return Intention(primary_goal="wait", planned_actions=["wait"], confidence=0.2)


class CautiousStrategy(PersonalityStrategy):
    """Loss-averse decision making with safety-first priorities.

    Cognitive model: Prospect Theory (Kahneman & Tversky). Losses loom larger
    than gains. Prefers security over opportunity. Hoards resources.

    Key differences from PersonalityStrategy:
    - Lowered flee threshold (easier to scare)
    - Rest comes BEFORE needs (safety-first)
    - Amplified urgency threshold (needs feel urgent sooner)
    - Gather and explore prioritized over social actions
    - Sharing requires hoarding threshold (≥2 items)
    - Attack is dead last (conflict avoidance)
    """

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with safety-first priority ordering."""
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Priority 0: Flee (LOWERED threshold — easier to scare)
        threat = reflection.threat_level
        effective_flee = self.thresholds.flee_threat * 0.6  # 40% easier to flee
        if threat > effective_flee:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )

        # Priority 1: Rest (BEFORE needs — safety first)
        energy = needs.get("energy", 100)
        if energy < 25:
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.9,
            )

        # Priority 2: Urgent needs (AMPLIFIED urgency — needs feel urgent sooner)
        amplified_urgency = effective_urgency + 10  # Needs feel urgent 10 points sooner
        survival_needs = {k: v for k, v in needs.items() if k in ("hunger", "thirst", "energy")}
        urgent_needs = {k: v for k, v in survival_needs.items() if v < amplified_urgency}

        if urgent_needs:
            most_urgent = min(urgent_needs, key=lambda k: urgent_needs[k])

            # Try inventory first
            item_needed = NEED_TO_ITEM.get(most_urgent)
            if item_needed and sensation.own_inventory.get(item_needed, 0) > 0:
                return Intention(
                    primary_goal=f"consume_{most_urgent}",
                    planned_actions=["eat_or_drink"],
                    confidence=0.9,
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
                    return Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )

        # Priority 3: Gather (BEFORE social — secure resources first)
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
                        confidence=0.6,  # Higher confidence than base
                    )

        # Priority 4: Explore (BEFORE social — find resources first)
        curiosity = traits.get("curiosity", 0.5)
        if (
            reflection.explore_affordance > self.EXPLORE_GATE
            and curiosity > self.thresholds.explore_curiosity
        ):
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.5,
            )

        # Priority 5: Socialize (gated)
        sociability = traits.get("sociability", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        effective_sociability = sociability * max(0.3, coop)
        visible_agents = sensation.visible_agents
        if (
            reflection.social_affordance > self.SOCIAL_GATE
            and effective_sociability > self.thresholds.socialize_threshold
            and visible_agents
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
                        confidence=0.6,
                    )

        # Priority 6: Share (DEPRIORITIZED + hoarding gate — only if have ≥2 items)
        resource_sharing = traits.get("resource_sharing", 0.5)
        effective_sharing = resource_sharing * coop
        total_items = sum(sensation.own_inventory.values())
        if (
            total_items >= 2
            and reflection.sharing_affordance > self.SHARING_GATE
            and effective_sharing > self.thresholds.share_generosity
            and sensation.own_inventory
            and visible_agents
        ):
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1 and (
                    agent_sum.apparent_health in ("injured", "critical") or effective_sharing > 0.6
                ):
                    return Intention(
                        primary_goal="share_resources",
                        target_agent_id=agent_sum.agent_id,
                        target_position=agent_sum.position,
                        planned_actions=["give_item"],
                        confidence=0.7,
                    )

        # Priority 7: Attack (DEAD LAST — conflict avoidance)
        aggression_val = traits.get("aggression", 0.5)
        if (
            reflection.combat_affordance > self.COMBAT_GATE
            and aggression_val > self.thresholds.attack_aggression
            and self._any_agent_on_same_tile(sensation)
        ):
            target = self._agent_on_same_tile(sensation)
            if target:
                return Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.5,  # Lower confidence than base
                )

        # Default: explore if energy allows, otherwise rest
        if needs.get("energy", 100) > 30:
            return Intention(
                primary_goal="explore", planned_actions=["move_explore"], confidence=0.3
            )
        return Intention(primary_goal="rest", planned_actions=["rest"], confidence=0.4)


class OptimisticStrategy(PersonalityStrategy):
    """Approach motivation with exploration-first priorities.

    Cognitive model: Approach motivation / optimism bias (Carver & Scheier).
    High flee threshold, exploration-first, approaches unknowns.

    Key differences from PersonalityStrategy:
    - Raised flee threshold (much harder to scare)
    - Explore comes BEFORE social (exploration-first)
    - Lowered explore_affordance gate (0.5x)
    - Lowered curiosity threshold for explore (0.7x base)
    - Expanded socialize range (approach all non-adjacent agents)
    """

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with exploration-first approach motivation."""
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Priority 0: Flee (RAISED threshold — much harder to scare)
        threat = reflection.threat_level
        effective_flee = min(0.95, self.thresholds.flee_threat * 1.5)  # 50% harder to flee
        if threat > effective_flee:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )

        # Priority 1: Urgent needs (same as base)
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
                    confidence=0.9,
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
                    return Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )

        # Priority 2: Rest if energy critically low (same as base)
        energy = needs.get("energy", 100)
        if energy < max(10, urgency_threshold * 0.5):
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.9,
            )

        # Priority 3: Explore (BEFORE social — exploration-first with lowered gates)
        curiosity = traits.get("curiosity", 0.5)

        # Lower curiosity threshold (70% of base) with halved affordance gate
        if (
            reflection.explore_affordance > self.EXPLORE_GATE * 0.5
            and curiosity > self.thresholds.explore_curiosity * 0.7
        ):
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.6,
            )

        # Priority 4: Share (same as base with affordance gates)
        resource_sharing = traits.get("resource_sharing", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        effective_sharing = resource_sharing * coop
        visible_agents = sensation.visible_agents
        if (
            reflection.sharing_affordance > self.SHARING_GATE
            and effective_sharing > self.thresholds.share_generosity
            and sensation.own_inventory
            and visible_agents
        ):
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1 and (
                    agent_sum.apparent_health in ("injured", "critical") or effective_sharing > 0.6
                ):
                    return Intention(
                        primary_goal="share_resources",
                        target_agent_id=agent_sum.agent_id,
                        target_position=agent_sum.position,
                        planned_actions=["give_item"],
                        confidence=0.7,
                    )

        # Priority 5: Socialize (EXPANDED range — approach any non-adjacent agent)
        sociability = traits.get("sociability", 0.5)
        effective_sociability = sociability * max(0.3, coop)
        if (
            reflection.social_affordance > self.SOCIAL_GATE
            and effective_sociability > self.thresholds.socialize_threshold
            and visible_agents
        ):
            nearest = self._nearest_agent(sensation)
            if nearest:
                dist = abs(nearest.position[0] - sensation.own_position[0]) + abs(
                    nearest.position[1] - sensation.own_position[1]
                )
                # Changed from dist > 1 to dist > 0 (approach any non-adjacent agent)
                if dist > 0:
                    return Intention(
                        primary_goal="socialize",
                        target_agent_id=nearest.agent_id,
                        target_position=nearest.position,
                        planned_actions=["move_toward_agent", "communicate"],
                        confidence=0.7,  # Higher confidence than base
                    )

        # Priority 6: Attack (same as base)
        aggression_val = traits.get("aggression", 0.5)
        if (
            reflection.combat_affordance > self.COMBAT_GATE
            and aggression_val > self.thresholds.attack_aggression
            and self._any_agent_on_same_tile(sensation)
        ):
            target = self._agent_on_same_tile(sensation)
            if target:
                return Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.7,
                )

        # Priority 7: Gather (same as base)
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
                        confidence=0.5,
                    )

        # Default: explore if energy allows, otherwise rest
        if needs.get("energy", 100) > 30:
            return Intention(
                primary_goal="explore", planned_actions=["move_explore"], confidence=0.3
            )
        return Intention(primary_goal="rest", planned_actions=["rest"], confidence=0.4)


class SocialPriorityStrategy(PersonalityStrategy):
    """Reciprocal altruism with interaction ledger and loneliness drive.

    Cognitive model: Social brain hypothesis (Dunbar) and Trivers' reciprocal
    altruism. Tracks interaction history, rewards cooperators, punishes defectors,
    and seeks social contact when isolated.

    Key differences from PersonalityStrategy:
    - Priority order: flee → needs → socialize → share → rest → explore → attack
    - Reciprocity ledger: +1 for positive interactions, -1 for negative
    - Share gate halved for cooperators (ledger > 0)
    - Refuse sharing with defectors (ledger < -1)
    - Loneliness drive: forced exploration after 3+ ticks alone
    - Attack suppression: raised threshold by 0.2
    - Group safety: treat rest_affordance as 1.0 when 2+ healthy agents visible
    """

    def __init__(self, thresholds: DecisionThresholds | None = None) -> None:
        """Initialize with reciprocity ledger and loneliness tracking."""
        super().__init__(thresholds)
        self._interaction_ledger: dict[str, int] = {}
        self._alone_ticks: int = 0

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with social-first priorities and reciprocity tracking."""
        traits = sensation.own_traits
        needs = sensation.own_needs
        visible_agents = sensation.visible_agents

        # Update reciprocity ledger from recent interactions
        for outcome in reflection.recent_interaction_outcomes:
            agent_key = str(outcome.other_agent_id)
            if agent_key not in self._interaction_ledger:
                self._interaction_ledger[agent_key] = 0
            self._interaction_ledger[agent_key] += 1 if outcome.was_positive else -1

        # Update loneliness tracking
        if not visible_agents:
            self._alone_ticks += 1
        else:
            self._alone_ticks = 0

        # Loneliness drive: force exploration after 3+ ticks alone
        if self._alone_ticks >= 3:
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.9,
            )

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Priority 0: Flee (same as base)
        threat = reflection.threat_level
        if threat > self.thresholds.flee_threat:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )

        # Priority 1: Urgent needs (same as base)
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
                    confidence=0.9,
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
                    return Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )

        # Priority 2: Socialize (BEFORE share — social-first)
        sociability = traits.get("sociability", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        effective_sociability = sociability * max(0.3, coop)
        if (
            reflection.social_affordance > self.SOCIAL_GATE
            and effective_sociability > self.thresholds.socialize_threshold
            and visible_agents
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
                        confidence=0.7,
                    )

        # Priority 3: Share (with reciprocity modulation)
        resource_sharing = traits.get("resource_sharing", 0.5)
        effective_sharing = resource_sharing * coop
        if sensation.own_inventory and visible_agents:
            for agent_sum in visible_agents:
                agent_key = str(agent_sum.agent_id)
                ledger_score = self._interaction_ledger.get(agent_key, 0)

                # Refuse defectors (ledger < -1)
                if ledger_score < -1:
                    continue

                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )

                # Halve sharing gate for cooperators (ledger > 0)
                effective_sharing_gate = (
                    self.SHARING_GATE * 0.5 if ledger_score > 0 else self.SHARING_GATE
                )

                if (
                    dist <= 1
                    and reflection.sharing_affordance > effective_sharing_gate
                    and effective_sharing > self.thresholds.share_generosity
                    and (
                        agent_sum.apparent_health in ("injured", "critical")
                        or effective_sharing > 0.6
                    )
                ):
                    return Intention(
                        primary_goal="share_resources",
                        target_agent_id=agent_sum.agent_id,
                        target_position=agent_sum.position,
                        planned_actions=["give_item"],
                        confidence=0.8 if ledger_score > 0 else 0.6,
                    )

        # Priority 4: Rest (with group safety bonus)
        energy = needs.get("energy", 100)
        effective_rest_affordance = reflection.rest_affordance

        # Group safety: if 2+ healthy agents visible, treat rest_affordance as 1.0
        healthy_count = sum(1 for agent in visible_agents if agent.apparent_health != "critical")
        if healthy_count >= 2:
            effective_rest_affordance = 1.0

        if energy < 40 and effective_rest_affordance > self.REST_GATE:
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.85 if healthy_count >= 2 else 0.7,
            )

        # Priority 5: Explore (same as base)
        curiosity = traits.get("curiosity", 0.5)
        if (
            reflection.explore_affordance > self.EXPLORE_GATE
            and curiosity > self.thresholds.explore_curiosity
        ):
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.6,
            )

        # Priority 6: Attack (SUPPRESSED — raised threshold by 0.2)
        aggression_val = traits.get("aggression", 0.5)
        effective_attack_threshold = self.thresholds.attack_aggression + 0.2
        if (
            reflection.combat_affordance > self.COMBAT_GATE
            and aggression_val >= effective_attack_threshold
            and self._any_agent_on_same_tile(sensation)
        ):
            target = self._agent_on_same_tile(sensation)
            if target:
                return Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.5,
                )

        # Default: explore or wait
        if needs.get("energy", 100) > 30:
            return Intention(
                primary_goal="explore", planned_actions=["move_explore"], confidence=0.4
            )
        return Intention(primary_goal="wait", planned_actions=["wait"], confidence=0.3)

    def export_state(self) -> dict:
        """Export state including reciprocity ledger and loneliness tracking."""
        return {
            "interaction_ledger": self._interaction_ledger.copy(),
            "alone_ticks": self._alone_ticks,
        }

    def import_state(self, state: dict) -> None:
        """Import state including reciprocity ledger and loneliness tracking."""
        self._interaction_ledger = state.get("interaction_ledger", {})
        self._alone_ticks = state.get("alone_ticks", 0)


class DualProcessStrategy(PersonalityStrategy):
    """System 1/System 2 mode-switching with past-success weighting.

    Cognitive model: Kahneman's dual-process theory. System 1 (fast, intuitive)
    under low threat and adequate needs. System 2 (slow, deliberative) under
    threat or critical needs. Tracks action outcomes and applies mode-switch costs.

    Key differences from PersonalityStrategy:
    - System 1 mode: delegates to base PersonalityStrategy cascade (no change)
    - System 2 mode: multi-factor utility scoring across all candidates
    - Past-success weight: 0.3 * success_rate added to each candidate score
    - Mode-switch cost: -0.15 confidence penalty when switching modes
    - Outcome tracking: last 10 outcomes per goal type
    """

    def __init__(self, thresholds: DecisionThresholds | None = None) -> None:
        """Initialize with action outcome tracking."""
        super().__init__(thresholds)
        self._action_outcomes: dict[str, list[bool]] = {}
        self._last_mode: str = "system1"
        self._last_goal: str | None = None

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention using System 1 or System 2 mode selection."""
        traits = sensation.own_traits
        needs = sensation.own_needs
        visible_agents = sensation.visible_agents

        # Determine mode selection
        all_needs_adequate = all(needs.get(k, 100) >= 20 for k in ("hunger", "thirst", "energy"))
        if reflection.threat_level < 0.5 and all_needs_adequate:
            current_mode = "system1"
        else:
            current_mode = "system2"

        # Calculate mode-switch cost
        mode_switch_penalty = 0.15 if current_mode != self._last_mode else 0.0
        self._last_mode = current_mode

        # System 1 mode: delegate to base PersonalityStrategy
        if current_mode == "system1":
            intention = super().form_intention(sensation, reflection)
            intention.confidence = max(0.0, intention.confidence - mode_switch_penalty)
            self._last_goal = intention.primary_goal
            return intention

        # System 2 mode: multi-factor utility scoring
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Compute candidate scores
        scores: dict[str, float] = {}

        # Flee score
        if reflection.threat_level > self.thresholds.flee_threat:
            scores["flee"] = reflection.threat_level * 1.5

        # Rest score
        energy = needs.get("energy", 100)
        if energy < 40:
            scores["rest"] = (1.0 - energy / 100.0) * reflection.rest_affordance

        # Attack score
        if visible_agents and self._any_agent_on_same_tile(sensation):
            aggression_val = traits.get("aggression", 0.5)
            scores["attack"] = aggression_val * reflection.combat_affordance

        # Share score
        if sensation.own_inventory and visible_agents:
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1 and (
                    agent_sum.apparent_health in ("injured", "critical")
                    or traits.get("resource_sharing", 0.5) > 0.6
                ):
                    resource_sharing = traits.get("resource_sharing", 0.5)
                    coop = traits.get("cooperation_tendency", 0.5)
                    scores["share_resources"] = (
                        resource_sharing * coop * reflection.sharing_affordance
                    )
                    break

        # Social score
        if visible_agents:
            sociability = traits.get("sociability", 0.5)
            coop = traits.get("cooperation_tendency", 0.5)
            scores["socialize"] = sociability * max(0.3, coop) * reflection.social_affordance

        # Explore score (always available)
        scores["explore"] = traits.get("curiosity", 0.5) * reflection.explore_affordance

        # Add past-success weight
        for goal, base_score in list(scores.items()):
            outcomes = self._action_outcomes.get(goal, [])
            if outcomes:
                success_rate = sum(1 for o in outcomes if o) / len(outcomes)
            else:
                success_rate = 0.5
            scores[goal] = base_score + (0.3 * success_rate)

        # Pick highest-scoring action
        if not scores:
            # Fallback: explore
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=max(0.0, 0.4 - mode_switch_penalty),
            )
            self._last_goal = "explore"
            return intention

        best_goal = max(scores, key=scores.get)  # type: ignore
        best_score = scores[best_goal]

        # Generate intention based on best goal
        if best_goal == "flee":
            intention = Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=max(
                    0.0, min(0.95, 0.6 + reflection.threat_level * 0.3) - mode_switch_penalty
                ),
            )
        elif best_goal == "rest":
            intention = Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=max(0.0, 0.8 - mode_switch_penalty),
            )
        elif best_goal == "attack":
            target = self._agent_on_same_tile(sensation)
            if target:
                intention = Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=max(0.0, 0.7 - mode_switch_penalty),
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=max(0.0, 0.4 - mode_switch_penalty),
                )
        elif best_goal == "share_resources":
            # Find adjacent injured/generous target
            target_agent = None
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1:
                    target_agent = agent_sum
                    break
            if target_agent:
                intention = Intention(
                    primary_goal="share_resources",
                    target_agent_id=target_agent.agent_id,
                    target_position=target_agent.position,
                    planned_actions=["give_item"],
                    confidence=max(0.0, 0.7 - mode_switch_penalty),
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=max(0.0, 0.4 - mode_switch_penalty),
                )
        elif best_goal == "socialize":
            nearest = self._nearest_agent(sensation)
            if nearest:
                intention = Intention(
                    primary_goal="socialize",
                    target_agent_id=nearest.agent_id,
                    target_position=nearest.position,
                    planned_actions=["move_toward_agent", "communicate"],
                    confidence=max(0.0, 0.6 - mode_switch_penalty),
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=max(0.0, 0.4 - mode_switch_penalty),
                )
        else:  # explore
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=max(0.0, 0.5 - mode_switch_penalty),
            )

        # Track outcome for PREVIOUS action (if available)
        if self._last_goal:
            if self._last_goal not in self._action_outcomes:
                self._action_outcomes[self._last_goal] = []
            self._action_outcomes[self._last_goal].append(reflection.last_action_succeeded)
            # Keep only last 10
            self._action_outcomes[self._last_goal] = self._action_outcomes[self._last_goal][-10:]

        self._last_goal = intention.primary_goal
        return intention

    def export_state(self) -> dict:
        """Export state including action outcomes and last mode."""
        return {
            "action_outcomes": {k: list(v) for k, v in self._action_outcomes.items()},
            "last_mode": self._last_mode,
            "last_goal": self._last_goal,
        }

    def import_state(self, state: dict) -> None:
        """Import state including action outcomes and last mode."""
        self._action_outcomes = {k: list(v) for k, v in state.get("action_outcomes", {}).items()}
        self._last_mode = state.get("last_mode", "system1")
        self._last_goal = state.get("last_goal")


class MetacognitiveMonitorStrategy(PersonalityStrategy):
    """Self-monitoring with confidence-based threshold modulation.

    Cognitive model: Nelson & Narens metacognitive monitoring framework.
    Tracks confidence history and adjusts decision thresholds based on
    self-efficacy. High self-efficacy → bolder actions. Low self-efficacy →
    conservative actions. Metacognitive restart after 5 consecutive low-confidence.

    Key differences from PersonalityStrategy:
    - Self-efficacy: rolling mean of last 20 confidence values
    - High efficacy (>0.7): bolder gates (-0.1) and flee threshold (-0.15)
    - Low efficacy (<0.4): conservative gates (+0.15) and flee threshold (+0.1)
    - Metacognitive restart: force explore after 5 consecutive low-confidence
    - Overconfidence correction: -0.2 confidence if last action failed with >0.7 confidence
    """

    def __init__(self, thresholds: DecisionThresholds | None = None) -> None:
        """Initialize with confidence history tracking."""
        super().__init__(thresholds)
        self._confidence_history: list[float] = []
        self._consecutive_low: int = 0
        self._last_confidence: float = 0.5

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with self-efficacy-modulated gates and thresholds."""
        traits = sensation.own_traits
        needs = sensation.own_needs
        visible_agents = sensation.visible_agents

        # Compute self-efficacy
        if self._confidence_history:
            self_efficacy = sum(self._confidence_history) / len(self._confidence_history)
        else:
            self_efficacy = 0.5

        # Metacognitive restart: force explore after 5 consecutive low-confidence
        if self._consecutive_low >= 5:
            self._consecutive_low = 0
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.7,
            )
            self._confidence_history.append(intention.confidence)
            self._confidence_history = self._confidence_history[-20:]
            self._last_confidence = intention.confidence
            return intention

        # Modulate gates and thresholds based on self-efficacy
        if self_efficacy > 0.7:
            # High efficacy: bolder
            effective_combat_gate = self.COMBAT_GATE - 0.1
            effective_sharing_gate = self.SHARING_GATE - 0.1
            effective_social_gate = self.SOCIAL_GATE - 0.1
            effective_rest_gate = self.REST_GATE - 0.1
            effective_explore_gate = self.EXPLORE_GATE - 0.1
            effective_flee = self.thresholds.flee_threat - 0.15
        elif self_efficacy < 0.4:
            # Low efficacy: conservative
            effective_combat_gate = self.COMBAT_GATE + 0.15
            effective_sharing_gate = self.SHARING_GATE + 0.15
            effective_social_gate = self.SOCIAL_GATE + 0.15
            effective_rest_gate = self.REST_GATE + 0.15
            effective_explore_gate = self.EXPLORE_GATE + 0.15
            effective_flee = self.thresholds.flee_threat + 0.1
        else:
            # Middle: default
            effective_combat_gate = self.COMBAT_GATE
            effective_sharing_gate = self.SHARING_GATE
            effective_social_gate = self.SOCIAL_GATE
            effective_rest_gate = self.REST_GATE
            effective_explore_gate = self.EXPLORE_GATE
            effective_flee = self.thresholds.flee_threat

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Priority 0: Flee (with modulated threshold)
        threat = reflection.threat_level
        if threat > effective_flee:
            intention = Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )
            self._update_confidence_tracking(intention, reflection)
            return intention

        # Priority 1: Urgent needs (same as base)
        survival_needs = {k: v for k, v in needs.items() if k in ("hunger", "thirst", "energy")}
        urgent_needs = {k: v for k, v in survival_needs.items() if v < effective_urgency}

        if urgent_needs:
            most_urgent = min(urgent_needs, key=lambda k: urgent_needs[k])

            # Try inventory first
            item_needed = NEED_TO_ITEM.get(most_urgent)
            if item_needed and sensation.own_inventory.get(item_needed, 0) > 0:
                intention = Intention(
                    primary_goal=f"consume_{most_urgent}",
                    planned_actions=["eat_or_drink"],
                    confidence=0.9,
                )
                self._update_confidence_tracking(intention, reflection)
                return intention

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
                    intention = Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )
                    self._update_confidence_tracking(intention, reflection)
                    return intention

        # Priority 2: Rest (with modulated gate)
        energy = needs.get("energy", 100)
        if energy < 40 and reflection.rest_affordance > effective_rest_gate:
            intention = Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.8,
            )
            self._update_confidence_tracking(intention, reflection)
            return intention

        # Priority 3: Attack (with modulated gate)
        aggression_val = traits.get("aggression", 0.5)
        if (
            reflection.combat_affordance > effective_combat_gate
            and aggression_val > self.thresholds.attack_aggression
            and self._any_agent_on_same_tile(sensation)
        ):
            target = self._agent_on_same_tile(sensation)
            if target:
                intention = Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.7,
                )
                self._update_confidence_tracking(intention, reflection)
                return intention

        # Priority 4: Share (with modulated gate)
        resource_sharing = traits.get("resource_sharing", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        effective_sharing = resource_sharing * coop
        if (
            reflection.sharing_affordance > effective_sharing_gate
            and effective_sharing > self.thresholds.share_generosity
            and sensation.own_inventory
            and visible_agents
        ):
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1 and (
                    agent_sum.apparent_health in ("injured", "critical") or effective_sharing > 0.6
                ):
                    intention = Intention(
                        primary_goal="share_resources",
                        target_agent_id=agent_sum.agent_id,
                        target_position=agent_sum.position,
                        planned_actions=["give_item"],
                        confidence=0.7,
                    )
                    self._update_confidence_tracking(intention, reflection)
                    return intention

        # Priority 5: Socialize (with modulated gate)
        sociability = traits.get("sociability", 0.5)
        effective_sociability = sociability * max(0.3, coop)
        if (
            reflection.social_affordance > effective_social_gate
            and effective_sociability > self.thresholds.socialize_threshold
            and visible_agents
        ):
            nearest = self._nearest_agent(sensation)
            if nearest:
                dist = abs(nearest.position[0] - sensation.own_position[0]) + abs(
                    nearest.position[1] - sensation.own_position[1]
                )
                if dist > 1:
                    intention = Intention(
                        primary_goal="socialize",
                        target_agent_id=nearest.agent_id,
                        target_position=nearest.position,
                        planned_actions=["move_toward_agent", "communicate"],
                        confidence=0.6,
                    )
                    self._update_confidence_tracking(intention, reflection)
                    return intention

        # Priority 6: Explore (with modulated gate)
        curiosity = traits.get("curiosity", 0.5)
        if (
            reflection.explore_affordance > effective_explore_gate
            and curiosity > self.thresholds.explore_curiosity
        ):
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.5,
            )
            self._update_confidence_tracking(intention, reflection)
            return intention

        # Priority 7: Gather opportunistic
        for tile in sensation.visible_tiles:
            tx, ty = tile.x, tile.y
            dist = abs(tx - sensation.own_position[0]) + abs(ty - sensation.own_position[1])
            if dist <= 1 and tile.resources:
                kind, qty = tile.resources[0]
                if qty > 0:
                    intention = Intention(
                        primary_goal="gather_opportunistic",
                        target_position=(tx, ty),
                        planned_actions=["gather"],
                        confidence=0.5,
                    )
                    self._update_confidence_tracking(intention, reflection)
                    return intention

        # Default: explore or wait
        if needs.get("energy", 100) > 30:
            intention = Intention(
                primary_goal="explore", planned_actions=["move_explore"], confidence=0.3
            )
        else:
            intention = Intention(primary_goal="wait", planned_actions=["wait"], confidence=0.2)

        self._update_confidence_tracking(intention, reflection)
        return intention

    def _update_confidence_tracking(self, intention: Intention, reflection: Reflection) -> None:
        """Update confidence history and apply overconfidence correction."""
        # Overconfidence correction: if last action failed with high confidence, reduce current
        if not reflection.last_action_succeeded and self._last_confidence > 0.7:
            intention.confidence = max(0.0, intention.confidence - 0.2)

        # Update history
        self._confidence_history.append(intention.confidence)
        self._confidence_history = self._confidence_history[-20:]  # Keep last 20

        # Track consecutive low confidence
        if intention.confidence < 0.3:
            self._consecutive_low += 1
        else:
            self._consecutive_low = 0

        self._last_confidence = intention.confidence

    def export_state(self) -> dict:
        """Export state including confidence history."""
        return {
            "confidence_history": self._confidence_history.copy(),
            "consecutive_low": self._consecutive_low,
            "last_confidence": self._last_confidence,
        }

    def import_state(self, state: dict) -> None:
        """Import state including confidence history."""
        self._confidence_history = state.get("confidence_history", [])
        self._consecutive_low = state.get("consecutive_low", 0)
        self._last_confidence = state.get("last_confidence", 0.5)


class AdaptiveResponseStrategy(PersonalityStrategy):
    """Habituation and novelty-seeking with sigmoid affordance gates.

    Cognitive model: Rescorla-Wagner learning and Weber-Fechner psychophysics.
    Uses sigmoid functions for affordance gates (gradual response curves).
    Applies habituation penalty to repeated goals and novelty bonus to novel goals.

    Key differences from PersonalityStrategy:
    - Sigmoid gates instead of binary thresholds
    - All-candidates simultaneous scoring (NOT priority cascade)
    - Habituation: -0.3 weight if goal appeared 3+ times in last 5 actions
    - Novelty bonus: +0.2 weight if goal hasn't appeared in last 10 actions
    - Tie-breaks favor novelty (least recent goal wins)
    - Survival override: urgent needs still prioritized before sigmoid scoring
    """

    def __init__(self, thresholds: DecisionThresholds | None = None) -> None:
        """Initialize with recent goals tracking."""
        super().__init__(thresholds)
        self._recent_goals: list[str] = []

    def _sigmoid(self, affordance: float, gate: float) -> float:
        """Compute sigmoid weight: 1 / (1 + exp(-10 * (affordance - gate)))."""
        return 1.0 / (1.0 + math.exp(-10.0 * (affordance - gate)))

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention using sigmoid gates and habituation/novelty modulation."""
        traits = sensation.own_traits
        needs = sensation.own_needs
        visible_agents = sensation.visible_agents

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Survival override: urgent needs handled BEFORE sigmoid scoring
        survival_needs = {k: v for k, v in needs.items() if k in ("hunger", "thirst", "energy")}
        urgent_needs = {k: v for k, v in survival_needs.items() if v < effective_urgency}

        if urgent_needs:
            most_urgent = min(urgent_needs, key=lambda k: urgent_needs[k])

            # Try inventory first
            item_needed = NEED_TO_ITEM.get(most_urgent)
            if item_needed and sensation.own_inventory.get(item_needed, 0) > 0:
                intention = Intention(
                    primary_goal=f"consume_{most_urgent}",
                    planned_actions=["eat_or_drink"],
                    confidence=0.9,
                )
                self._recent_goals.append(intention.primary_goal)
                self._recent_goals = self._recent_goals[-15:]
                return intention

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
                    intention = Intention(
                        primary_goal=f"{'gather' if at_resource else 'seek'}_{most_urgent}",
                        target_position=target_pos,
                        planned_actions=["gather" if at_resource else "move_toward_resource"],
                        confidence=0.8 if at_resource else 0.6,
                    )
                    self._recent_goals.append(intention.primary_goal)
                    self._recent_goals = self._recent_goals[-15:]
                    return intention

        # Sigmoid-weighted all-candidates scoring
        weights: dict[str, float] = {}

        # Flee weight
        flee_weight = self._sigmoid(reflection.threat_level, self.thresholds.flee_threat) * 1.2
        if flee_weight > 0:
            weights["flee"] = flee_weight

        # Rest weight (only if energy < 40)
        energy = needs.get("energy", 100)
        if energy < 40:
            rest_weight = self._sigmoid(reflection.rest_affordance, self.REST_GATE) * (
                1.0 - energy / 100.0
            )
            weights["rest"] = rest_weight

        # Attack weight (only if agents on same tile)
        if visible_agents and self._any_agent_on_same_tile(sensation):
            aggression_val = traits.get("aggression", 0.5)
            attack_weight = (
                self._sigmoid(reflection.combat_affordance, self.COMBAT_GATE) * aggression_val
            )
            weights["attack"] = attack_weight

        # Share weight (only if inventory and adjacent agents)
        if sensation.own_inventory and visible_agents:
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1:
                    resource_sharing = traits.get("resource_sharing", 0.5)
                    coop = traits.get("cooperation_tendency", 0.5)
                    share_weight = (
                        self._sigmoid(reflection.sharing_affordance, self.SHARING_GATE)
                        * resource_sharing
                        * coop
                    )
                    weights["share_resources"] = share_weight
                    break

        # Social weight (only if agents visible)
        if visible_agents:
            sociability = traits.get("sociability", 0.5)
            coop = traits.get("cooperation_tendency", 0.5)
            social_weight = (
                self._sigmoid(reflection.social_affordance, self.SOCIAL_GATE)
                * sociability
                * max(0.3, coop)
            )
            weights["socialize"] = social_weight

        # Explore weight (always available)
        curiosity = traits.get("curiosity", 0.5)
        explore_weight = self._sigmoid(reflection.explore_affordance, self.EXPLORE_GATE) * curiosity
        weights["explore"] = explore_weight

        # Apply habituation and novelty
        last_5 = self._recent_goals[-5:] if len(self._recent_goals) >= 5 else self._recent_goals
        last_10 = self._recent_goals[-10:] if len(self._recent_goals) >= 10 else self._recent_goals

        for goal in list(weights.keys()):
            # Habituation: -0.3 if goal appeared 3+ times in last 5
            if last_5.count(goal) >= 3:
                weights[goal] -= 0.3

            # Novelty bonus: +0.2 if goal not in last 10
            if goal not in last_10:
                weights[goal] += 0.2

        # Select highest-weighted action (tie-breaks favor novelty = least recent)
        if not weights:
            # Fallback: explore
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.4,
            )
            self._recent_goals.append(intention.primary_goal)
            self._recent_goals = self._recent_goals[-15:]
            return intention

        # Tie-break: find least recent goal among tied candidates
        max_weight = max(weights.values())
        tied_goals = [g for g, w in weights.items() if w == max_weight]

        if len(tied_goals) > 1:
            # Pick least recently used goal
            best_goal = None
            best_recency = -1
            for goal in tied_goals:
                try:
                    recency = len(self._recent_goals) - self._recent_goals[::-1].index(goal)
                except ValueError:
                    # Not in history → maximally novel
                    recency = 0
                if best_goal is None or recency < best_recency:
                    best_goal = goal
                    best_recency = recency
        else:
            best_goal = tied_goals[0]

        # Generate intention based on best goal
        if best_goal == "flee":
            intention = Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + reflection.threat_level * 0.3),
            )
        elif best_goal == "rest":
            intention = Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.75,
            )
        elif best_goal == "attack":
            target = self._agent_on_same_tile(sensation)
            if target:
                intention = Intention(
                    primary_goal="attack",
                    target_agent_id=target.agent_id,
                    target_position=target.position,
                    planned_actions=["attack_target"],
                    confidence=0.7,
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=0.4,
                )
        elif best_goal == "share_resources":
            # Find adjacent agent
            target_agent = None
            for agent_sum in visible_agents:
                dist = abs(agent_sum.position[0] - sensation.own_position[0]) + abs(
                    agent_sum.position[1] - sensation.own_position[1]
                )
                if dist <= 1:
                    target_agent = agent_sum
                    break
            if target_agent:
                intention = Intention(
                    primary_goal="share_resources",
                    target_agent_id=target_agent.agent_id,
                    target_position=target_agent.position,
                    planned_actions=["give_item"],
                    confidence=0.7,
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=0.4,
                )
        elif best_goal == "socialize":
            nearest = self._nearest_agent(sensation)
            if nearest:
                intention = Intention(
                    primary_goal="socialize",
                    target_agent_id=nearest.agent_id,
                    target_position=nearest.position,
                    planned_actions=["move_toward_agent", "communicate"],
                    confidence=0.6,
                )
            else:
                intention = Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=0.4,
                )
        else:  # explore
            intention = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.5,
            )

        # Track recent goals
        self._recent_goals.append(intention.primary_goal)
        self._recent_goals = self._recent_goals[-15:]  # Keep last 15

        return intention

    def export_state(self) -> dict:
        """Export state including recent goals."""
        return {
            "recent_goals": self._recent_goals.copy(),
        }

    def import_state(self, state: dict) -> None:
        """Import state including recent goals."""
        self._recent_goals = state.get("recent_goals", [])
