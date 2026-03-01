"""Quarantine decision strategy: avoids agents seen attacking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cogniarch.awareness.types import Expression, Intention, Reflection, Sensation
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.cognition.thresholds import DecisionThresholds
from cogniarch.simulation.actions import Action, ActionType, Direction

if TYPE_CHECKING:
    pass


class QuarantineStrategy:
    """Maintains a blacklist of hostile agents and avoids them.

    Wraps PersonalityStrategy but tracks agents that have been observed
    attacking. When a blacklisted agent is nearby, overrides decision to flee.

    This creates defensive social memory: agents remember threats and
    maintain safe distance from known aggressors.
    """

    def __init__(self, thresholds: DecisionThresholds | None = None):
        """Initialize with optional custom thresholds.

        Args:
            thresholds: Decision thresholds passed to inner PersonalityStrategy.
        """
        self._inner = PersonalityStrategy(thresholds=thresholds)
        self._trust_scores: dict[str, float] = {}  # agent_id -> trust score (0.0-1.0)

    @property
    def thresholds(self) -> DecisionThresholds:
        """Expose thresholds for unwrap_to_personality compatibility."""
        return self._inner.thresholds

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention with trust-based override for hostile agents."""
        visible_agents = sensation.visible_agents

        # Update trust scores from visible agents
        for agent_summary in visible_agents:
            agent_id_str = str(agent_summary.agent_id)

            # Initialize with default trust if unknown
            if agent_id_str not in self._trust_scores:
                self._trust_scores[agent_id_str] = 0.5

            # Update trust based on observed behavior
            if agent_summary.last_action == "attack":
                self._trust_scores[agent_id_str] = max(0.0, self._trust_scores[agent_id_str] - 0.3)
            elif agent_summary.last_action == "give":
                self._trust_scores[agent_id_str] = min(1.0, self._trust_scores[agent_id_str] + 0.1)
            elif agent_summary.last_action:  # Visible and not attacking
                self._trust_scores[agent_id_str] = min(1.0, self._trust_scores[agent_id_str] + 0.02)

        # Decay trust scores toward 0.3 (forgiveness)
        for agent_id_str in list(self._trust_scores.keys()):
            if self._trust_scores[agent_id_str] < 0.3:
                self._trust_scores[agent_id_str] = min(0.3, self._trust_scores[agent_id_str] + 0.01)

        # SAFE ZONE: If all visible agents have trust > 0.7, just use inner
        if visible_agents and all(
            self._trust_scores.get(str(agent.agent_id), 0.5) > 0.7 for agent in visible_agents
        ):
            return self._inner.form_intention(sensation, reflection)

        # Check for threats from low-trust agents
        if visible_agents:
            own_pos = sensation.own_position

            # Find closest agent and check their trust
            closest = None
            min_dist = float("inf")

            for agent_summary in visible_agents:
                dist = abs(agent_summary.position[0] - own_pos[0]) + abs(
                    agent_summary.position[1] - own_pos[1]
                )
                if dist < min_dist:
                    min_dist = dist
                    closest = agent_summary

            if closest:
                closest_trust = self._trust_scores.get(str(closest.agent_id), 0.5)

                # FLEE from low-trust agents when close
                if closest_trust < 0.2 and min_dist <= 2:
                    return Intention(
                        primary_goal="flee",
                        target_agent_id=closest.agent_id,
                        target_position=closest.position,
                        planned_actions=["flee"],
                        confidence=0.9,
                    )

                # DEFENSIVE ATTACK if very low trust on same tile
                if closest_trust < 0.1 and min_dist == 0:
                    return Intention(
                        primary_goal="defend",
                        target_agent_id=closest.agent_id,
                        target_position=closest.position,
                        planned_actions=["attack_defensive"],
                        confidence=0.8,
                    )

        # Get intention from inner strategy
        intention = self._inner.form_intention(sensation, reflection)

        # OVERRIDE sharing/socializing with low-trust targets
        if intention.target_agent_id:
            target_trust = self._trust_scores.get(str(intention.target_agent_id), 0.5)

            if intention.primary_goal == "share_resources" and target_trust < 0.6:
                # Change to explore instead
                return Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=0.5,
                )

            if intention.primary_goal == "socialize" and target_trust < 0.4:
                # Change to explore instead
                return Intention(
                    primary_goal="explore",
                    planned_actions=["move_explore"],
                    confidence=0.5,
                )

        return intention

    def express(
        self, sensation: Sensation, reflection: Reflection, intention: Intention
    ) -> Expression:
        """Express intention with flee/defend override if needed."""
        # Handle flee from low-trust agent
        if intention.primary_goal == "flee" and intention.target_position:
            # Flee away from the low-trust agent
            direction = self._direction_away(sensation.own_position, intention.target_position)
            if direction:
                return Expression(
                    action=Action(type=ActionType.MOVE, direction=direction),
                    internal_monologue=f"Fleeing from untrusted agent {intention.target_agent_id}!",
                )

        # Handle defensive attack
        if intention.primary_goal == "defend" and intention.target_agent_id:
            return Expression(
                action=Action(type=ActionType.ATTACK, target_agent_id=intention.target_agent_id),
                internal_monologue=f"Defending against hostile agent {intention.target_agent_id}!",
            )

        # Delegate to inner strategy
        return self._inner.express(sensation, reflection, intention)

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

    def export_state(self) -> dict:
        """Export trust scores for persistence."""
        return {"trust_scores": dict(self._trust_scores)}

    def import_state(self, data: dict) -> None:
        """Import trust scores from saved state."""
        if "trust_scores" in data:
            self._trust_scores = dict(data["trust_scores"])
