"""Emergence-aware strategy: wraps an inner strategy with emergence-informed reasoning.

Follows the same delegation pattern as TheoryOfMindStrategy:
- Reads EmergentContext from Sensation (passive, no cost)
- Overrides inner strategy ONLY when emergence patterns warrant a different decision
- Delegates all other decisions to the inner strategy
"""

from __future__ import annotations

from typing import Any

from cogniarch.awareness.types import Expression, Intention, Reflection, Sensation
from cogniarch.simulation.actions import Action, ActionType


class EmergenceAwareStrategy:
    """Wraps any DecisionStrategy to add emergence-informed decision-making.

    Before the inner strategy forms an intention, this wrapper:
    1. Reads EmergentContext from current Sensation
    2. Checks for high-priority emergence situations
    3. If warranted, overrides or modulates the inner strategy's intention
    4. Otherwise delegates entirely
    """

    def __init__(self, inner_strategy: Any | None = None):
        if inner_strategy is None:
            from cogniarch.cognition.strategies.personality import PersonalityStrategy
            inner_strategy = PersonalityStrategy()
        self._inner = inner_strategy

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        ctx = sensation.emergent_context

        # Get inner strategy's intention first
        intention = self._inner.form_intention(sensation, reflection)

        # Territory response: retreat from foreign territory under threat
        if (
            ctx.am_in_foreign_territory
            and reflection.threat_level > 0.5
            and intention.primary_goal not in ("flee", "leave_territory", "attack")
        ):
            territory = ctx.active_territories[0] if ctx.active_territories else None
            if territory:
                return Intention(
                    primary_goal="leave_territory",
                    target_position=self._away_from(
                        sensation.own_position, territory.center
                    ),
                    planned_actions=["move_away"],
                    confidence=0.7,
                )

        # Cluster exploitation: boost confidence in social actions
        if ctx.am_in_cluster and intention.primary_goal in (
            "trade", "share", "socialize", "give",
        ):
            intention.confidence = min(1.0, intention.confidence * 1.15)

        # Sharing network: bias toward cooperation when inner has low confidence
        if (
            ctx.am_in_sharing_network
            and ctx.cooperation_signal > 0.4
            and intention.confidence < 0.5
        ):
            # Only override if there are trade partners nearby
            if sensation.own_inventory and sensation.visible_agents:
                intention = Intention(
                    primary_goal="trade",
                    target_agent_id=(
                        ctx.sharing_networks[0].partner_ids[0]
                        if ctx.sharing_networks and ctx.sharing_networks[0].partner_ids
                        else None
                    ),
                    planned_actions=["trade"],
                    confidence=0.6,
                )

        return intention

    def express(
        self, sensation: Sensation, reflection: Reflection, intention: Intention
    ) -> Expression:
        # Handle leave_territory by moving away
        if intention.primary_goal == "leave_territory" and intention.target_position:
            from cogniarch.simulation.actions import Direction

            dx = intention.target_position[0] - sensation.own_position[0]
            dy = intention.target_position[1] - sensation.own_position[1]

            if abs(dx) >= abs(dy):
                direction = Direction.EAST if dx > 0 else Direction.WEST
            else:
                direction = Direction.SOUTH if dy > 0 else Direction.NORTH

            return Expression(
                action=Action(type=ActionType.MOVE, direction=direction),
                internal_monologue="Leaving foreign territory",
            )

        return self._inner.express(sensation, reflection, intention)

    @staticmethod
    def _away_from(
        own_pos: tuple[int, int], center: tuple[float, float]
    ) -> tuple[int, int]:
        """Compute a position moving away from center."""
        dx = own_pos[0] - center[0]
        dy = own_pos[1] - center[1]
        # Move 3 tiles away from center
        scale = 3
        if dx == 0 and dy == 0:
            return (own_pos[0] + scale, own_pos[1])
        return (
            int(own_pos[0] + (dx / max(abs(dx), abs(dy))) * scale),
            int(own_pos[1] + (dy / max(abs(dx), abs(dy))) * scale),
        )
