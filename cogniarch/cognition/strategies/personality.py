"""Personality-driven decision strategy with trait-biased behavior."""

from __future__ import annotations

import math

from cogniarch.awareness.types import (
    AgentSummary,
    Expression,
    Intention,
    Reflection,
    Sensation,
)
from cogniarch.cognition.thresholds import DecisionThresholds
from cogniarch.communication.protocol import MessageType, create_message
from cogniarch.simulation.actions import Action, ActionType, Direction

NEED_TO_RESOURCE = {
    "hunger": "berry_bush",
    "thirst": "water_source",
}

NEED_TO_ITEM = {
    "hunger": "berries",
    "thirst": "water",
}

NEED_TO_ACTION = {
    "hunger": ActionType.EAT,
    "thirst": ActionType.DRINK,
}


class PersonalityStrategy:
    """Trait-biased decision making with affordance gates.

    Every decision branch is gated by two signals:
    1. Affordance (architecture-computed): "Does this situation afford action X?"
    2. Trait (archetype-owned): "Am I the kind of agent that does X?"

    Both must pass for an action to be selected. This makes architecture
    matter for ALL branches, not just flee (via threat_level).

    Personality traits:
    - cooperation_tendency → weighs helping others vs self-interest
    - curiosity → weighs explore vs exploit
    - risk_tolerance → threshold at which needs become "urgent"
    - resource_sharing → willingness to GIVE items
    - aggression → tendency to ATTACK vs FLEE vs negotiate
    - sociability → tendency to move toward other agents + send messages
    """

    # Affordance gate thresholds: low by design.
    # They filter "is this action conceivable?" not "is this action optimal?"
    COMBAT_GATE = 0.3  # Attacking requires more situational confidence
    SHARING_GATE = 0.2
    SOCIAL_GATE = 0.2
    REST_GATE = 0.25
    EXPLORE_GATE = 0.2

    def __init__(self, thresholds: DecisionThresholds | None = None):
        """Initialize with optional custom thresholds.

        Args:
            thresholds: Decision thresholds. Defaults to standard values.
        """
        self.thresholds = thresholds if thresholds is not None else DecisionThresholds()

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention modulated by personality traits and affordance gates.

        Each branch checks: affordance > gate (situation affords it?)
        AND trait > threshold (agent is inclined?). Architecture affects
        affordances; archetype affects traits. Both must pass.
        """
        traits = sensation.own_traits
        needs = sensation.own_needs

        # Risk tolerance shifts urgency thresholds
        risk_tol = traits.get("risk_tolerance", 0.5)
        urgency_threshold = 30 - (risk_tol * 20)  # range: 10-30

        # Architecture's urgency bias shifts when needs feel pressing
        effective_urgency = urgency_threshold - reflection.urgency_modifier * 20
        # cautious (+0.15): urgency_threshold + 3 → triggers sooner
        # optimistic (-0.15): urgency_threshold - 3 → triggers later

        # Priority 0: High threat overrides — flee if danger is assessed as severe
        # Architecture differences manifest through threat_level perception.
        threat = reflection.threat_level
        effective_flee = self.thresholds.flee_threat + (risk_tol - 0.5) * 0.3
        if threat > effective_flee:
            return Intention(
                primary_goal="flee",
                planned_actions=["flee"],
                confidence=min(0.95, 0.6 + threat * 0.3),
            )

        # Priority 1: Urgent needs (threshold modulated by risk_tolerance + architecture)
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

        # Priority 2: Rest if energy critically low — gated by rest affordance
        energy = needs.get("energy", 100)
        if energy < max(10, urgency_threshold * 0.5):
            if reflection.rest_affordance > self.REST_GATE:
                return Intention(
                    primary_goal="rest",
                    planned_actions=["rest"],
                    confidence=0.9,
                )
            # Survival override: rest even if unsafe when nearly dead
            if energy < 10:
                return Intention(
                    primary_goal="rest",
                    planned_actions=["rest"],
                    confidence=0.95,
                )

        # Priority 3: Agent interactions — gated by affordances
        aggression_val = traits.get("aggression", 0.5)
        sociability = traits.get("sociability", 0.5)
        coop = traits.get("cooperation_tendency", 0.5)
        visible_agents = sensation.visible_agents

        if visible_agents:
            # Attack: affordance gate + trait gate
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

            # Approach + threaten: combat affordance + moderate aggression
            if reflection.combat_affordance > self.COMBAT_GATE and aggression_val > 0.5:
                nearest = self._nearest_agent(sensation)
                if nearest:
                    return Intention(
                        primary_goal="approach_threaten",
                        target_agent_id=nearest.agent_id,
                        target_position=nearest.position,
                        planned_actions=["move_toward_agent", "threaten"],
                        confidence=0.6,
                    )

            # Share: affordance gate + trait gate
            sharing = traits.get("resource_sharing", 0.5)
            effective_sharing = sharing * coop
            if (
                reflection.sharing_affordance > self.SHARING_GATE
                and effective_sharing > self.thresholds.share_generosity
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
                            confidence=0.7,
                        )

            # Socialize: affordance gate + trait gate (only if NOT adjacent)
            effective_sociability = sociability * max(0.3, coop)
            if (
                reflection.social_affordance > self.SOCIAL_GATE
                and effective_sociability > self.thresholds.socialize_threshold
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

        # Priority 4: Exploration — affordance gate + curiosity gate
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
                confidence=0.5,
            )

        # Priority 5: Gather whatever is around (own tile or adjacent)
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
        if needs.get("energy", 100) < 50:
            return Intention(primary_goal="rest", planned_actions=["rest"], confidence=0.4)
        return Intention(primary_goal="wait", planned_actions=["wait"], confidence=0.2)

    def express(
        self, sensation: Sensation, reflection: Reflection, intention: Intention
    ) -> Expression:
        """Convert intention to concrete action + optional message."""
        traits = sensation.own_traits

        match intention.primary_goal:
            case "rest":
                return Expression(action=Action(type=ActionType.REST))

            case "wait":
                return Expression(action=Action(type=ActionType.WAIT))

            case "flee":
                # Flee away from visible agents (or random direction if none)
                if sensation.visible_agents:
                    nearest = self._nearest_agent(sensation)
                    if nearest:
                        direction = self._direction_away(sensation.own_position, nearest.position)
                        if direction:
                            return Expression(
                                action=Action(type=ActionType.MOVE, direction=direction),
                                internal_monologue="Threat detected — fleeing!",
                            )
                # Fallback: move in exploration pattern
                return self._express_explore(sensation)

            case goal if goal.startswith("consume_"):
                need = goal.removeprefix("consume_")
                action_type = NEED_TO_ACTION.get(need, ActionType.WAIT)
                return Expression(action=Action(type=action_type))

            case goal if goal.startswith("gather"):
                resource_kind = None
                for tile in sensation.visible_tiles:
                    if (tile.x, tile.y) == sensation.own_position and tile.resources:
                        resource_kind = tile.resources[0][0]
                        break
                expr = Expression(action=Action(type=ActionType.GATHER, target=resource_kind))
                # Share resource location with nearby agents
                if (
                    sensation.visible_agents
                    and traits.get("sociability", 0.5) > 0.3
                    and intention.target_position
                ):
                    nearest = self._nearest_agent(sensation)
                    if nearest:
                        pos = intention.target_position
                        msg = create_message(
                            tick=sensation.tick,
                            sender_id=None,  # Filled by awareness loop
                            receiver_id=nearest.agent_id,
                            message_type=MessageType.INFORM,
                            content=f"Resource at ({pos[0]}, {pos[1]})",
                            payload={"resource_pos": list(intention.target_position)},
                        )
                        expr.message = msg
                return expr

            case goal if goal.startswith("seek_"):
                return self._express_move_toward(sensation, intention)

            case "explore":
                return self._express_explore(sensation)

            case "socialize":
                expr = self._express_move_toward(sensation, intention)
                # Add a friendly message if sociable
                if traits.get("sociability", 0.5) > 0.5 and intention.target_agent_id:
                    msg = create_message(
                        tick=sensation.tick,
                        sender_id=None,  # Filled by awareness loop
                        receiver_id=intention.target_agent_id,
                        message_type=MessageType.INFORM,
                        content="Hello! I'm nearby.",
                    )
                    expr.message = msg
                return expr

            case "approach_threaten":
                expr = self._express_move_toward(sensation, intention)
                if intention.target_agent_id:
                    msg = create_message(
                        tick=sensation.tick,
                        sender_id=None,
                        receiver_id=intention.target_agent_id,
                        message_type=MessageType.THREAT,
                        content="Leave this area!",
                        payload={"demand": "leave"},
                    )
                    expr.message = msg
                return expr

            case "attack":
                if intention.target_agent_id:
                    return Expression(
                        action=Action(
                            type=ActionType.ATTACK,
                            target_agent_id=intention.target_agent_id,
                        ),
                        internal_monologue=f"Attacking agent {intention.target_agent_id}",
                    )
                return Expression(action=Action(type=ActionType.WAIT))

            case "share_resources":
                if intention.target_agent_id and sensation.own_inventory:
                    item = next(iter(sensation.own_inventory))
                    return Expression(
                        action=Action(
                            type=ActionType.GIVE,
                            target=item,
                            target_agent_id=intention.target_agent_id,
                            quantity=1,
                        ),
                        internal_monologue=f"Giving {item} to {intention.target_agent_id}",
                    )
                return Expression(action=Action(type=ActionType.WAIT))

            case _:
                return Expression(action=Action(type=ActionType.WAIT))

    def _express_move_toward(self, sensation: Sensation, intention: Intention) -> Expression:
        """Move toward intention's target position."""
        if intention.target_position:
            direction = self._direction_toward(sensation.own_position, intention.target_position)
            if direction:
                return Expression(action=Action(type=ActionType.MOVE, direction=direction))
        return Expression(action=Action(type=ActionType.WAIT))

    def _express_explore(self, sensation: Sensation) -> Expression:
        """Move in an exploration direction, avoiding water."""
        directions = list(Direction)
        idx = sensation.tick % len(directions)
        ax, ay = sensation.own_position

        for i in range(len(directions)):
            d = directions[(idx + i) % len(directions)]
            dx, dy = d.value
            tx, ty = ax + dx, ay + dy
            for tile in sensation.visible_tiles:
                if (tile.x, tile.y) == (tx, ty) and tile.tile_type != "water":
                    return Expression(action=Action(type=ActionType.MOVE, direction=d))

        return Expression(action=Action(type=ActionType.WAIT))

    def _find_nearest_resource(
        self, sensation: Sensation, resource_kind: str
    ) -> tuple[int, int] | None:
        """Find nearest tile with desired resource (includes agent's own tile)."""
        ax, ay = sensation.own_position
        best_dist = float("inf")
        best_pos = None

        for tile in sensation.visible_tiles:
            if tile.tile_type == "water" and resource_kind != "water_source":
                continue
            for kind, qty in tile.resources:
                if kind == resource_kind and qty > 0:
                    dist = math.sqrt((tile.x - ax) ** 2 + (tile.y - ay) ** 2)
                    if dist < best_dist:
                        best_dist = dist
                        best_pos = (tile.x, tile.y)

        return best_pos

    def _direction_toward(
        self, from_pos: tuple[int, int], to_pos: tuple[int, int]
    ) -> Direction | None:
        """Get cardinal direction toward target."""
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        if dx == 0 and dy == 0:
            return None
        if abs(dx) >= abs(dy):
            return Direction.EAST if dx > 0 else Direction.WEST
        else:
            return Direction.SOUTH if dy > 0 else Direction.NORTH

    def _direction_away(
        self, from_pos: tuple[int, int], threat_pos: tuple[int, int]
    ) -> Direction | None:
        """Get cardinal direction away from threat."""
        dx = from_pos[0] - threat_pos[0]
        dy = from_pos[1] - threat_pos[1]
        if dx == 0 and dy == 0:
            # On same tile — flee north as fallback
            return Direction.NORTH
        if abs(dx) >= abs(dy):
            return Direction.EAST if dx > 0 else Direction.WEST
        else:
            return Direction.SOUTH if dy > 0 else Direction.NORTH

    def _any_agent_on_same_tile(self, sensation: Sensation) -> bool:
        """Check if any visible agent is on our tile."""
        for tile in sensation.visible_tiles:
            if (tile.x, tile.y) == sensation.own_position:
                return len(tile.occupants) > 0
        return False

    def _agent_on_same_tile(self, sensation: Sensation) -> AgentSummary | None:
        """Get first visible agent on our tile."""
        for agent in sensation.visible_agents:
            if agent.position == sensation.own_position:
                return agent
        return None

    def _nearest_agent(self, sensation: Sensation) -> AgentSummary | None:
        """Find nearest visible agent."""
        ax, ay = sensation.own_position
        best_dist = float("inf")
        best = None
        for agent in sensation.visible_agents:
            dist = abs(agent.position[0] - ax) + abs(agent.position[1] - ay)
            if dist < best_dist:
                best_dist = dist
                best = agent
        return best
