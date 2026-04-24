"""BayesianEvaluation: Bayesian belief-tracking EvaluationStrategy.

Wraps ReflectionModule for base computation (need_trends, interactions,
base affordances) and adds Bayesian belief tracking via BeliefState.

Key behaviors:
- Lazy-creates BeliefState in registry on first evaluate() call
- Updates beliefs from visible_agents and visible_tiles each tick
- Computes threat from BOTH visible AND remembered-but-unseen hostile agents
- Ambient threat from remembered agents decays over ~100 ticks
- Blends base explore_affordance with entropy signal
- Penalizes combat_affordance by threat uncertainty (threat_variance)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.cognition.beliefs import BeliefState, beta_mean

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent


class BayesianEvaluation:
    """Evaluation strategy with Bayesian belief tracking.

    Implements EvaluationStrategy protocol.  All per-agent state lives in
    the AgentRegistry (keyed by agent_id); this object is stateless and
    safe to share across multiple agents in the same architecture.
    """

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        decay_rate: float = 0.01,
    ) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.decay_rate = decay_rate
        self._base = ReflectionModule()

    # ------------------------------------------------------------------
    # EvaluationStrategy protocol
    # ------------------------------------------------------------------

    def evaluate(self, agent: Agent, engine: Any, sensation: Sensation) -> Reflection:
        """Build a Reflection with Bayesian threat/opportunity/entropy signals."""
        beliefs = self._get_or_create_beliefs(agent, engine)

        # 1. Update beliefs from this tick's observations
        self._update_beliefs(beliefs, agent, sensation)

        # 2. Compute Bayesian threat (visible + ambient from remembered)
        threat_level = self._compute_threat(beliefs, agent, sensation)

        # 3. Compute opportunity from nearby resource beliefs
        opportunity_score = self._compute_opportunity(beliefs, sensation)

        # 4. Maintain beliefs: decay toward prior, evict stale entries
        beliefs.decay()
        beliefs.evict_stale()

        # 5. Compute and cache entropy + threat_variance (after decay for freshness)
        beliefs.entropy = beliefs.compute_entropy()
        beliefs.threat_variance = beliefs.compute_threat_variance()

        # 6. Delegate base computation for need_trends, interactions, base affordances
        base = self._base.evaluate(agent, engine, sensation)

        # 7. Build Reflection blending base affordances with Bayesian modulation
        return Reflection(
            last_action_succeeded=base.last_action_succeeded,
            need_trends=base.need_trends,
            recent_interaction_outcomes=base.recent_interaction_outcomes,
            threat_level=threat_level,
            opportunity_score=opportunity_score,
            # Uncertainty suppresses combat: high threat_variance → less combat
            combat_affordance=max(
                0.0, min(1.0, base.combat_affordance - beliefs.threat_variance * 0.3)
            ),
            sharing_affordance=base.sharing_affordance,
            social_affordance=base.social_affordance,
            rest_affordance=base.rest_affordance,
            # Entropy drives exploration: blend base (opportunity) with uncertainty
            explore_affordance=max(
                0.0, min(1.0, base.explore_affordance * 0.5 + beliefs.entropy * 0.5)
            ),
            urgency_modifier=base.urgency_modifier,
            # Bayesian metadata — for strategy + deliberation
            belief_entropy=beliefs.entropy,
            threat_variance=beliefs.threat_variance,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_or_create_beliefs(self, agent: Agent, engine: Any) -> BeliefState:
        """Lazy-create BeliefState in the registry on first call."""
        beliefs = engine.registry.get_cognitive_state(agent.agent_id, "bayesian")
        if beliefs is None:
            beliefs = BeliefState(
                prior_alpha=self.prior_alpha,
                prior_beta=self.prior_beta,
                decay_rate=self.decay_rate,
            )
            engine.registry.register_cognitive_state(agent.agent_id, "bayesian", beliefs)
        return beliefs  # type: ignore[return-value]

    def _update_beliefs(
        self, beliefs: BeliefState, agent: Agent, sensation: Sensation
    ) -> None:
        """Update agent hostility and tile resource beliefs from this tick."""
        tick = sensation.tick

        for agent_summary in sensation.visible_agents:
            aid = str(agent_summary.agent_id)
            target_is_self = agent_summary.last_action_target == agent.agent_id
            beliefs.observe_agent_action(
                aid,
                agent_summary.last_action,
                target_is_self=target_is_self,
                tick=tick,
            )

        for tile in sensation.visible_tiles:
            beliefs.observe_tile((tile.x, tile.y), bool(tile.resources), tick)

    def _compute_threat(
        self, beliefs: BeliefState, agent: Agent, sensation: Sensation
    ) -> float:
        """Threat from visible agents (full) + remembered hostile agents (ambient).

        Visible agents contribute their full posterior hostility estimate.
        Remembered-but-unseen hostile agents (hostility > 0.6) contribute
        decaying ambient threat: `hostility * max(0, 1 - staleness/100) * 0.3`

        Final: min(1.0, max(visible_threat, ambient_threat, 0.05))
        The 0.05 floor reflects minimal baseline caution with no evidence.
        """
        tick = sensation.tick
        visible_ids = {str(a.agent_id) for a in sensation.visible_agents}

        # Visible agents — full contribution via posterior mean
        visible_threat = 0.0
        for aid, (a, b) in beliefs.agent_hostility.items():
            if aid in visible_ids:
                hostility = beta_mean(a, b)
                visible_threat = max(visible_threat, hostility)

        # Remembered but currently unseen — decaying ambient contribution
        ambient_threat = 0.0
        for aid, (a, b) in beliefs.agent_hostility.items():
            if aid not in visible_ids:
                hostility = beta_mean(a, b)
                if hostility > 0.6:  # Only worry about agents believed hostile
                    last_seen = beliefs.agent_last_seen.get(aid, 0)
                    staleness = tick - last_seen
                    decay_factor = max(0.0, min(1.0, 1.0 - staleness / 100.0))
                    ambient = hostility * decay_factor * 0.3
                    ambient_threat = max(ambient_threat, ambient)

        return min(1.0, max(visible_threat, ambient_threat, 0.05))

    def _compute_opportunity(
        self, beliefs: BeliefState, sensation: Sensation
    ) -> float:
        """Opportunity from nearby tile beliefs (manhattan dist <= 5).

        Returns average posterior resource-richness for nearby tiles.
        Falls back to 0.3 (mild opportunity) when no nearby beliefs exist.
        """
        own_x, own_y = sensation.own_position
        nearby_means = [
            beta_mean(a, b)
            for (tx, ty), (a, b) in beliefs.resource_richness.items()
            if abs(tx - own_x) + abs(ty - own_y) <= 5
        ]
        return sum(nearby_means) / len(nearby_means) if nearby_means else 0.3
