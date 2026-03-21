"""Bayesian belief tracking for the Bayesian cognitive architecture.

BeliefState maintains Beta distributions over world state:
- Agent hostility: P(agent X is hostile)
- Resource richness: P(tile at position has resources)

Beliefs are updated from observations each tick, decay toward prior
over time, and are evicted (LRU) when over capacity.

Implements the CognitiveState protocol for registry storage and
checkpoint serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def beta_mean(alpha: float, beta: float) -> float:
    """Mean of Beta(alpha, beta) distribution."""
    return alpha / (alpha + beta)


def beta_variance(alpha: float, beta: float) -> float:
    """Variance of Beta(alpha, beta) distribution."""
    total = alpha + beta
    return (alpha * beta) / (total * total * (total + 1))


def beta_entropy_proxy(alpha: float, beta: float) -> float:
    """Entropy proxy for Beta distribution, normalized to [0, 1].

    Uses concentration as proxy: higher concentration = more evidence = lower entropy.
    Beta(1,1) = uniform = maximum uncertainty → returns ~1.0.
    Beta(50,50) = very certain → returns ~0.02.
    """
    concentration = alpha + beta
    return min(1.0, max(0.0, 2.0 / concentration))


# Capacity limits to prevent unbounded memory growth
MAX_AGENT_BELIEFS = 50
MAX_TILE_BELIEFS = 200

# Evidence weights for hostility updates
_HOSTILE_EVIDENCE = {
    "attack_direct": 1.0,    # Attacked me directly
    "attack_observed": 0.5,  # Observed attacking someone else
}
_FRIENDLY_EVIDENCE = {
    "give": 1.0,             # Gave resources
    "socialize": 0.3,        # Socialized
}


@dataclass
class BeliefState:
    """Per-agent Bayesian belief state.

    Stored in AgentRegistry. Updated by BayesianEvaluation each tick.
    Read by BayesianStrategy via Reflection fields (not directly).
    """

    # Beta distributions: (alpha, beta) pairs
    agent_hostility: dict[str, tuple[float, float]] = field(default_factory=dict)
    resource_richness: dict[tuple[int, int], tuple[float, float]] = field(default_factory=dict)

    # Staleness tracking for LRU eviction
    agent_last_seen: dict[str, int] = field(default_factory=dict)
    tile_last_seen: dict[tuple[int, int], int] = field(default_factory=dict)

    # Derived (cached per-tick by evaluation)
    entropy: float = 1.0
    threat_variance: float = 0.25

    # Config
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    decay_rate: float = 0.01

    def observe_agent_action(
        self, agent_id: str, action: str, *, target_is_self: bool = False, tick: int = 0
    ) -> None:
        """Update hostility belief based on observed action.

        Args:
            agent_id: ID of the observed agent
            action: What action they performed
            target_is_self: Whether the action targeted this agent
            tick: Current simulation tick
        """
        if action == "attack":
            alpha_inc = _HOSTILE_EVIDENCE["attack_direct"] if target_is_self else _HOSTILE_EVIDENCE["attack_observed"]
            a, b = self.agent_hostility.get(agent_id, (self.prior_alpha, self.prior_beta))
            self.agent_hostility[agent_id] = (a + alpha_inc, b)
            self.agent_last_seen[agent_id] = tick
        elif action == "give":
            a, b = self.agent_hostility.get(agent_id, (self.prior_alpha, self.prior_beta))
            self.agent_hostility[agent_id] = (a, b + _FRIENDLY_EVIDENCE["give"])
            self.agent_last_seen[agent_id] = tick
        elif action == "socialize":
            a, b = self.agent_hostility.get(agent_id, (self.prior_alpha, self.prior_beta))
            self.agent_hostility[agent_id] = (a, b + _FRIENDLY_EVIDENCE["socialize"])
            self.agent_last_seen[agent_id] = tick
        # Neutral actions (move, gather, rest, "") — no update

    def observe_tile(self, position: tuple[int, int], has_resources: bool, tick: int = 0) -> None:
        """Update resource richness belief for a tile position.

        Args:
            position: (x, y) tile coordinates
            has_resources: Whether resources were observed
            tick: Current simulation tick
        """
        a, b = self.resource_richness.get(position, (self.prior_alpha, self.prior_beta))
        if has_resources:
            self.resource_richness[position] = (a + 1.0, b)
        else:
            self.resource_richness[position] = (a, b + 1.0)
        self.tile_last_seen[position] = tick

    def decay(self) -> None:
        """Pull all beliefs toward prior each tick. Prevents certainty lock-in.

        Uses prior-pull formula: alpha = alpha * (1 - rate) + prior * rate
        At rate=0.01, after 100 ticks beliefs retain ~36.6% of deviation from prior.
        """
        if self.decay_rate <= 0:
            return

        rate = self.decay_rate
        pa = self.prior_alpha
        pb = self.prior_beta

        for agent_id, (a, b) in list(self.agent_hostility.items()):
            self.agent_hostility[agent_id] = (
                a * (1 - rate) + pa * rate,
                b * (1 - rate) + pb * rate,
            )

        for pos, (a, b) in list(self.resource_richness.items()):
            self.resource_richness[pos] = (
                a * (1 - rate) + pa * rate,
                b * (1 - rate) + pb * rate,
            )

    def compute_entropy(self) -> float:
        """Average entropy across all Beta distributions. Higher = more uncertain."""
        if not self.agent_hostility and not self.resource_richness:
            return 1.0  # Maximum uncertainty when no beliefs
        entropies = []
        for a, b in self.agent_hostility.values():
            entropies.append(beta_entropy_proxy(a, b))
        for a, b in self.resource_richness.values():
            entropies.append(beta_entropy_proxy(a, b))
        return sum(entropies) / len(entropies) if entropies else 1.0

    def compute_threat_variance(self) -> float:
        """Mean variance of hostility beliefs. High = uncertain about threats.

        Beta(a,b) variance = ab / ((a+b)^2 * (a+b+1))
        Beta(1,1) variance = 1/12 ≈ 0.0833
        Returns 0.25 if no beliefs (maximum uncertainty).
        """
        if not self.agent_hostility:
            return 0.25
        variances = [beta_variance(a, b) for a, b in self.agent_hostility.values()]
        return sum(variances) / len(variances)

    def evict_stale(self) -> None:
        """Evict oldest entries if over capacity limits."""
        # Evict agents
        if len(self.agent_hostility) > MAX_AGENT_BELIEFS:
            # Sort by last_seen tick, keep newest
            sorted_agents = sorted(
                self.agent_hostility.keys(),
                key=lambda aid: self.agent_last_seen.get(aid, 0),
            )
            to_remove = sorted_agents[: len(self.agent_hostility) - MAX_AGENT_BELIEFS]
            for aid in to_remove:
                del self.agent_hostility[aid]
                self.agent_last_seen.pop(aid, None)

        # Evict tiles
        if len(self.resource_richness) > MAX_TILE_BELIEFS:
            sorted_tiles = sorted(
                self.resource_richness.keys(),
                key=lambda pos: self.tile_last_seen.get(pos, 0),
            )
            to_remove = sorted_tiles[: len(self.resource_richness) - MAX_TILE_BELIEFS]
            for pos in to_remove:
                del self.resource_richness[pos]
                self.tile_last_seen.pop(pos, None)

    # --- CognitiveState protocol ---

    def state_type(self) -> str:
        return "bayesian"

    def export_state(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "agent_hostility": {k: list(v) for k, v in self.agent_hostility.items()},
            "resource_richness": {
                f"{k[0]},{k[1]}": list(v) for k, v in self.resource_richness.items()
            },
            "agent_last_seen": dict(self.agent_last_seen),
            "tile_last_seen": {
                f"{k[0]},{k[1]}": v for k, v in self.tile_last_seen.items()
            },
            "entropy": self.entropy,
            "threat_variance": self.threat_variance,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "decay_rate": self.decay_rate,
        }

    def import_state(self, data: dict[str, Any]) -> None:
        """Restore from serialized dict."""
        self.agent_hostility = {
            k: tuple(v) for k, v in data.get("agent_hostility", {}).items()
        }
        self.resource_richness = {
            tuple(int(x) for x in k.split(",")): tuple(v)
            for k, v in data.get("resource_richness", {}).items()
        }
        self.agent_last_seen = data.get("agent_last_seen", {})
        self.tile_last_seen = {
            tuple(int(x) for x in k.split(",")): v
            for k, v in data.get("tile_last_seen", {}).items()
        }
        self.entropy = data.get("entropy", 1.0)
        self.threat_variance = data.get("threat_variance", 0.25)
        self.prior_alpha = data.get("prior_alpha", 1.0)
        self.prior_beta = data.get("prior_beta", 1.0)
        self.decay_rate = data.get("decay_rate", 0.01)
