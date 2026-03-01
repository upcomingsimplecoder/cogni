"""Mimetic decision strategy: copies healthiest neighbor's action."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cogniarch.awareness.types import Expression, Intention, Reflection, Sensation
from cogniarch.cognition.strategies.personality import PersonalityStrategy
from cogniarch.cognition.thresholds import DecisionThresholds

if TYPE_CHECKING:
    pass


class MimeticStrategy:
    """Copies the action of the healthiest visible agent.

    Wraps PersonalityStrategy and attempts to mimic the most successful
    neighbor's behavior. Falls back to personality-driven behavior if:
    - No agents are visible
    - No healthier agent is found
    - Mimicked action cannot be executed

    This creates emergent social learning: successful strategies spread
    through observation rather than explicit communication.
    """

    def __init__(self, thresholds: DecisionThresholds | None = None):
        """Initialize with optional custom thresholds.

        Args:
            thresholds: Decision thresholds passed to inner PersonalityStrategy.
        """
        self._inner = PersonalityStrategy(thresholds=thresholds)
        self._observed_actions: dict[str, dict[str, int]] = {}  # agent_id -> {action -> count}

    @property
    def thresholds(self) -> DecisionThresholds:
        """Expose thresholds for unwrap_to_personality compatibility."""
        return self._inner.thresholds

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Form intention by mimicking healthiest neighbor, or fall back to personality."""
        visible_agents = sensation.visible_agents

        # No agents to mimic: use personality
        if not visible_agents:
            return self._inner.form_intention(sensation, reflection)

        # Update observed actions from visible agents
        for agent_summary in visible_agents:
            if agent_summary.last_action:
                agent_id_str = str(agent_summary.agent_id)
                if agent_id_str not in self._observed_actions:
                    self._observed_actions[agent_id_str] = {}
                action_str = agent_summary.last_action
                self._observed_actions[agent_id_str][action_str] = (
                    self._observed_actions[agent_id_str].get(action_str, 0) + 1
                )

        # CONFORMITY PRESSURE: Check if 2+ agents did the same action
        action_counts: dict[str, int] = {}
        for agent_summary in visible_agents:
            if agent_summary.last_action:
                action_counts[agent_summary.last_action] = (
                    action_counts.get(agent_summary.last_action, 0) + 1
                )

        # If 2+ agents performed same action, mimic it (unless it's attack)
        for action, count in action_counts.items():
            if count >= 2 and action != "attack":
                # Find any agent who did this action to get details
                for agent_summary in visible_agents:
                    if agent_summary.last_action == action:
                        mimicked_action = action
                        target_id = agent_summary.last_action_target
                        # Jump to mimicry logic
                        return self._execute_mimicry(
                            mimicked_action, target_id, agent_summary, sensation, reflection
                        )

        # Find healthiest visible agent (lowered threshold: > 25 instead of > own_health)
        own_health = sensation.own_needs.get("health", 100)
        healthiest = None
        best_health = 0  # Start at 0 to find absolute best, not relative to self

        for agent_summary in visible_agents:
            # Rough health estimation from apparent_health category
            if agent_summary.apparent_health == "healthy":
                estimated_health = 80  # healthy: 60+
            elif agent_summary.apparent_health == "injured":
                estimated_health = 45  # injured: 30-60
            else:  # critical
                estimated_health = 15  # critical: <30

            # Lower threshold: mimic any agent not critical (> 25)
            if estimated_health > 25 and estimated_health > best_health:
                best_health = estimated_health
                healthiest = agent_summary

        # No suitable agent found: use personality
        if healthiest is None or not healthiest.last_action:
            return self._inner.form_intention(sensation, reflection)

        # REPERTOIRE MEMORY: Use most frequent action if we have 5+ observations
        agent_id_str = str(healthiest.agent_id)
        if agent_id_str in self._observed_actions:
            total_observations = sum(self._observed_actions[agent_id_str].values())
            if total_observations >= 5:
                # Use most frequent action
                most_frequent = max(
                    self._observed_actions[agent_id_str].items(), key=lambda item: item[1]
                )
                mimicked_action = most_frequent[0]
                target_id = healthiest.last_action_target
            else:
                mimicked_action = healthiest.last_action
                target_id = healthiest.last_action_target
        else:
            mimicked_action = healthiest.last_action
            target_id = healthiest.last_action_target

        # ANTI-MIMICRY: Skip if mimicked action is attack
        if mimicked_action == "attack":
            return self._inner.form_intention(sensation, reflection)

        # Execute mimicry
        return self._execute_mimicry(mimicked_action, target_id, healthiest, sensation, reflection)

    def _execute_mimicry(
        self,
        mimicked_action: str,
        target_id,
        agent_summary,
        sensation: Sensation,
        reflection: Reflection,
    ) -> Intention:
        """Execute mimicry of observed action."""
        # Map observed action types to intentions
        if mimicked_action == "attack" and target_id:
            return Intention(
                primary_goal="attack",
                target_agent_id=target_id,
                target_position=agent_summary.position,
                planned_actions=["attack_target"],
                confidence=0.6,
            )
        elif mimicked_action == "gather":
            # Mimic gathering: look for resources on visible tiles
            for tile in sensation.visible_tiles:
                if tile.resources:
                    return Intention(
                        primary_goal="gather_opportunistic",
                        target_position=(tile.x, tile.y),
                        planned_actions=["gather"],
                        confidence=0.5,
                    )
        elif mimicked_action == "rest":
            return Intention(
                primary_goal="rest",
                planned_actions=["rest"],
                confidence=0.7,
            )
        elif mimicked_action == "move":
            # Mimic exploration pattern
            return Intention(
                primary_goal="explore",
                planned_actions=["move_explore"],
                confidence=0.5,
            )

        # Cannot mimic action: fall back to personality
        return self._inner.form_intention(sensation, reflection)

    def express(
        self, sensation: Sensation, reflection: Reflection, intention: Intention
    ) -> Expression:
        """Delegate expression to inner PersonalityStrategy."""
        return self._inner.express(sensation, reflection, intention)
