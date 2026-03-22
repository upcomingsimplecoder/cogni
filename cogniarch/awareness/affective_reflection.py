"""AffectiveEvaluation: emotion-modulated EvaluationStrategy.

Wraps ReflectionModule for base computation and adds Functional Triad
emotion tracking via AffectiveState.

Key behaviors:
- Lazy-creates AffectiveState in registry on first evaluate() call
- Initializes emotional baselines from agent personality traits
- Extracts events from Sensation/Reflection and updates emotions
- Modulates affordances multiplicatively (not additively)
- threat_sensitivity does NOT touch combat_affordance (prevents feedback loop)
- Sets emotional_valence and regulation_level on Reflection for downstream use
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.cognition.affect import AffectiveState

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent


class AffectiveEvaluation:
    """Evaluation strategy with Functional Triad emotion modulation.

    Implements EvaluationStrategy protocol. All per-agent state lives in
    the AgentRegistry; this object is stateless and safe to share across
    multiple agents in the same architecture.
    """

    def __init__(self) -> None:
        self._base = ReflectionModule()

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Build a Reflection with emotion-modulated affordances."""
        affect = self._get_or_create_affect(agent, engine, sensation)

        # 1. Delegate base computation first (need interaction outcomes for events)
        base = self._base.evaluate(agent, engine, sensation)

        # 2. Extract events from sensation + base reflection, update emotions
        events = self._extract_events(agent, sensation, base)
        affect.update_from_events(events)

        # 3. Decay emotions toward baselines (regulation-modulated)
        affect.decay()

        # 4. Modulate affordances multiplicatively
        threat_level = min(1.0, base.threat_level * (1 + affect.threat_sensitivity * 0.5))
        explore_affordance = min(
            1.0, base.explore_affordance * (1 + affect.reward_sensitivity * 0.3)
        )
        sharing_affordance = min(
            1.0, base.sharing_affordance * (1 + affect.social_bonding * 0.5)
        )
        social_affordance = min(
            1.0, base.social_affordance * (1 + affect.social_bonding * 0.3)
        )

        # 5. Build Reflection with emotional metadata
        return Reflection(
            last_action_succeeded=base.last_action_succeeded,
            need_trends=base.need_trends,
            recent_interaction_outcomes=base.recent_interaction_outcomes,
            threat_level=threat_level,
            opportunity_score=base.opportunity_score,
            combat_affordance=base.combat_affordance,  # NOT modulated by emotion
            sharing_affordance=sharing_affordance,
            social_affordance=social_affordance,
            rest_affordance=base.rest_affordance,
            explore_affordance=explore_affordance,
            urgency_modifier=base.urgency_modifier,
            emotional_valence=affect.compute_valence(),
            regulation_level=affect.regulation_capacity,
        )

    def _get_or_create_affect(
        self, agent: Agent, engine: Any, sensation: Sensation
    ) -> AffectiveState:
        """Lazy-create AffectiveState in the registry on first call."""
        affect = engine.registry.get_cognitive_state(agent.agent_id, "affective")
        if affect is None:
            affect = AffectiveState()
            affect.init_baselines(sensation.own_traits)
            engine.registry.register_cognitive_state(agent.agent_id, "affective", affect)
        return affect  # type: ignore[return-value]

    def _extract_events(
        self, agent: Agent, sensation: Sensation, base: Reflection
    ) -> list[str]:
        """Map Sensation + Reflection data to emotion event strings."""
        events: list[str] = []

        # Attacked by visible agent targeting self
        for vis_agent in sensation.visible_agents:
            if vis_agent.last_action == "attack":
                if vis_agent.last_action_target == agent.agent_id:
                    events.append("attacked")

        # Witnessed suffering (critically injured agent nearby)
        for vis_agent in sensation.visible_agents:
            if vis_agent.apparent_health == "critical":
                events.append("witnessed_suffering")
                break

        # Found resources on adjacent tiles
        own_x, own_y = sensation.own_position
        for tile in sensation.visible_tiles:
            dist = abs(tile.x - own_x) + abs(tile.y - own_y)
            if dist <= 1 and tile.resources:
                events.append("found_resources")
                break

        # Critical needs
        critical_needs = sum(1 for v in sensation.own_needs.values() if v < 20)
        if critical_needs >= 1:
            events.append("needs_critical")

        # Interaction outcomes from base Reflection
        for outcome in base.recent_interaction_outcomes:
            if outcome.interaction_type in ("trade", "shared_info", "was_helped"):
                if outcome.was_positive:
                    events.append("received")
                else:
                    events.append("rejected")
            elif outcome.interaction_type == "attacked":
                if outcome.was_positive:
                    events.append("attack_succeeded")
                else:
                    events.append("attack_failed")

        # Default: nothing happened
        if not events:
            events.append("nothing_happened")

        return events
