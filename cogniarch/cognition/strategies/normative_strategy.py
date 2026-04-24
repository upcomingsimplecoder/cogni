"""Normative decision strategy with conformity-shifted thresholds.

Reads norm_conformity and norm_violation_observed from NormativeEvaluation's
reflection output to shift social thresholds and scale confidence.

Key differences from PersonalityStrategy:
- All affordance gates apply
- High conformity lowers share/socialize thresholds (more prosocial)
- Low conformity raises share threshold and lowers attack threshold (more self-interested)
- Violation observed mildly lowers flee threshold (avoid norm-breaking area)
- confidence = max(0.15, conformity * 0.7 + 0.3)
- NO approach_threaten branch
"""

from __future__ import annotations

from cogniarch.awareness.types import Intention, Reflection, Sensation
from cogniarch.cognition.strategies.personality import (
    NEED_TO_ITEM,
    NEED_TO_RESOURCE,
    PersonalityStrategy,
)


class NormativeStrategy(PersonalityStrategy):
    """Normative agent: conformity pressure shifts social thresholds and commitment.

    Affordance gates remain active. Threshold shifts are based on norm_conformity
    and norm_violation_observed read from Reflection — both None for non-normative
    architectures and default to 0.5 / False respectively.
    """

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with conformity-shifted thresholds and conformity-scaled confidence."""
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Read normative metadata — None when architecture is non-normative
        _conformity = getattr(reflection, "norm_conformity", None)
        conformity: float = _conformity if _conformity is not None else 0.5
        _violation = getattr(reflection, "norm_violation_observed", None)
        violation_observed: bool = _violation if _violation is not None else False

        # Read norm expected action for compliance gate
        _expected = getattr(reflection, "norm_expected_action", None)
        norm_expected: str | None = _expected if _expected is not None else None
        _norm_conf = getattr(reflection, "norm_confidence", None)
        norm_confidence: float = _norm_conf if _norm_conf is not None else 0.0

        # Confidence from conformity: conformist agents commit more fully
        confidence = max(0.15, conformity * 0.7 + 0.3)

        # Risk tolerance (same as base)
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)  # range: 10-30
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20

        # Conformity-shifted flee threshold: violation observed → flee sooner (avoid area)
        effective_flee = self.thresholds.flee_threat + (risk_tol - 0.5) * 0.3
        if violation_observed:
            effective_flee -= 0.05  # slightly easier to flee from norm-breaking area

        # Conformity-shifted attack threshold: low conformity → easier to attack (self-interested)
        effective_attack = self.thresholds.attack_aggression
        if conformity < 0.3:
            effective_attack -= (0.3 - conformity) * 0.1

        # Conformity-shifted share threshold:
        #   high conformity → more prosocial (lower threshold → share more freely)
        #   low conformity  → more self-interested (higher threshold → harder to share)
        effective_share = self.thresholds.share_generosity
        if conformity > 0.5:
            effective_share -= (conformity - 0.5) * 0.2
        elif conformity < 0.3:
            effective_share += (0.3 - conformity) * 0.15

        # Conformity-shifted socialize threshold: high conformity → more prosocial
        effective_socialize = self.thresholds.socialize_threshold
        if conformity > 0.5:
            effective_socialize -= (conformity - 0.5) * 0.15

        # === PRIORITY CHAIN ===

        # Priority 0: Flee on severe or conformity-amplified threat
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
            # Attack: affordance gate + conformity-lowered trait gate
            if (
                reflection.combat_affordance > self.COMBAT_GATE
                and aggression_val > effective_attack
                and self._any_agent_on_same_tile(sensation)
            ):
                target = self._agent_on_same_tile(sensation)
                if target:
                    candidate = Intention(
                        primary_goal="attack",
                        target_agent_id=target.agent_id,
                        target_position=target.position,
                        planned_actions=["attack_target"],
                        confidence=confidence * 0.7,
                    )
                    return self._norm_check(candidate, norm_expected, conformity, norm_confidence, confidence)

            # Share: affordance gate + conformity-shifted trait gate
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
                        candidate = Intention(
                            primary_goal="share_resources",
                            target_agent_id=agent_sum.agent_id,
                            target_position=agent_sum.position,
                            planned_actions=["give_item"],
                            confidence=confidence * 0.7,
                        )
                        return self._norm_check(candidate, norm_expected, conformity, norm_confidence, confidence)

            # Socialize: affordance gate + conformity-shifted trait gate (only if NOT adjacent)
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
                        candidate = Intention(
                            primary_goal="socialize",
                            target_agent_id=nearest.agent_id,
                            target_position=nearest.position,
                            planned_actions=["move_toward_agent", "communicate"],
                            confidence=confidence * 0.6,
                        )
                        return self._norm_check(candidate, norm_expected, conformity, norm_confidence, confidence)

        # Priority 4: Explore — affordance gate + curiosity gate (before gather, matching PersonalityStrategy)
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
            candidate = Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=confidence * 0.5,
            )
            return self._norm_check(candidate, norm_expected, conformity, norm_confidence, confidence)

        # Priority 5: Gather from adjacent tiles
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

    # ------------------------------------------------------------------
    # Norm compliance gate
    # ------------------------------------------------------------------

    def _norm_check(
        self,
        candidate: Intention,
        norm_expected: str | None,
        conformity: float,
        norm_confidence: float,
        base_confidence: float,
    ) -> Intention:
        """Check if candidate action violates norm; maybe swap to norm-compliant.

        Only overrides when norm_pressure (conformity × norm_confidence) > 0.4
        and the candidate doesn't match the expected action.
        """
        if norm_expected is None:
            return candidate  # No norm → no constraint

        # Map norm expected actions to primary_goal prefixes
        goal = candidate.primary_goal
        if self._goal_matches_norm(goal, norm_expected):
            return candidate  # Already compliant

        # How strong is the override pressure?
        norm_pressure = conformity * norm_confidence
        if norm_pressure > 0.4:
            # Strong enough to override — create norm-compliant intention
            return Intention(
                primary_goal=norm_expected,
                planned_actions=[norm_expected],
                confidence=base_confidence * norm_pressure,
            )

        return candidate

    @staticmethod
    def _goal_matches_norm(goal: str, norm_expected: str) -> bool:
        """Check if a primary_goal is compatible with the norm-expected action."""
        # Direct match
        if goal == norm_expected:
            return True
        # Prefix matches: "share_resources" matches "share", "gather_food" matches "gather"
        if goal.startswith(norm_expected):
            return True
        # "consume_hunger" and similar are survival actions, not norm-comparable
        if goal.startswith("consume_") or goal.startswith("seek_"):
            return True  # Survival actions are always "compliant"
        if goal == "flee":
            return True  # Fleeing is always acceptable
        return False
