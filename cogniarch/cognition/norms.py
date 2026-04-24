"""Normative state: frequency-based behavioral norms and reputation tracking.

Tracks:
- Norms: what actions agents typically take in each context (frequency-based)
- Reputation: which agents follow/violate norms (asymmetric update)
- Conformity pressure: how much norms influence this agent's behavior

Norms are learned through observation only — agents watch what others do.
Implements the CognitiveState protocol for registry storage and checkpoint.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

# Capacity limits
MAX_NORM_CONTEXTS = 20
MAX_REPUTATION_ENTRIES = 50

# Context classification priority (highest priority first)
CONTEXT_PRIORITY = [
    ("threatened", lambda s, r: r.threat_level > 0.5),
    ("desperate", lambda s, r: any(v < 20 for v in s.own_needs.values())),
    ("crowded", lambda s, r: len(s.visible_agents) >= 3),
    ("resource_nearby", lambda s, r: any(
        abs(t.x - s.own_position[0]) + abs(t.y - s.own_position[1]) <= 2
        and any(qty > 0 for _, qty in t.resources)
        for t in s.visible_tiles
    )),
    ("isolated", lambda s, r: len(s.visible_agents) == 0),
]


@dataclass
class NormState:
    """Per-agent normative state tracking group behavioral conventions."""

    # Learned norms: context → {action → frequency [0,1]}
    norms: dict[str, dict[str, float]] = field(default_factory=dict)

    # Observation confidence: context → total observation count
    observation_counts: dict[str, int] = field(default_factory=dict)

    # Reputation: agent_id → compliance score [0, 1]
    reputation: dict[str, float] = field(default_factory=dict)

    # Last interaction tick per agent (for LRU eviction)
    reputation_last_seen: dict[str, int] = field(default_factory=dict)

    # How much norms influence behavior [0.1, 0.9]
    conformity_pressure: float = 0.5
    conformity_baseline: float = 0.5  # personality-derived, decay target

    # Config
    learning_rate: float = 0.02
    reputation_gain: float = 0.02
    reputation_loss: float = 0.05
    conformity_decay_rate: float = 0.01
    violation_threshold: float = 0.2  # action freq below this = violation

    def init_baselines(self, traits: dict) -> None:
        """Set conformity baseline from personality traits.

        Higher cooperation_tendency → more conformist personality.
        Formula: baseline = 0.3 + 0.3 * cooperation_tendency
        Range: [0.3, 0.6] for cooperation in [0, 1].
        """
        cooperation = traits.get("cooperation_tendency", 0.5)
        self.conformity_baseline = 0.3 + 0.3 * cooperation
        self.conformity_pressure = self.conformity_baseline

    def classify_context(self, sensation: Any, reflection: Any) -> str:
        """Classify the current situation into a named context.

        Iterates CONTEXT_PRIORITY in order; returns the first label whose
        predicate evaluates True. Falls back to "stable" when none match.
        """
        for label, predicate in CONTEXT_PRIORITY:
            if predicate(sensation, reflection):
                return label
        return "stable"

    def observe_action(
        self, context: str, agent_id: str, action: str, tick: int
    ) -> None:
        """Update norm frequencies from an observed action via EMA.

        The observed action's frequency moves toward 1.0; all other
        currently-tracked actions in this context move toward 0.0.
        After frequency updates, reputation is adjusted based on whether
        the action matches the expected norm or constitutes a violation.

        Args:
            context: Situation label (from classify_context).
            agent_id: The agent who performed the action.
            action: The action performed.
            tick: Current simulation tick (for LRU tracking).
        """
        lr = self.learning_rate

        # Initialise context dict if new
        context_norms = self.norms.setdefault(context, {})

        # Snapshot violation status BEFORE EMA update
        # First-ever actions (not in norms yet) are never violations
        was_violation = self.is_violation(context, action)
        expected_before = self.get_expected_action(context)

        # EMA update: observed action moves toward 1, others toward 0
        old_freq = context_norms.get(action, 0.0)
        context_norms[action] = old_freq * (1 - lr) + lr

        for other_action in list(context_norms):
            if other_action != action:
                context_norms[other_action] = context_norms[other_action] * (1 - lr)

        # Increment observation count for this context
        self.observation_counts[context] = self.observation_counts.get(context, 0) + 1

        # Reputation update — uses pre-update violation status
        current_rep = self.reputation.get(agent_id, 0.5)

        if expected_before is not None and action == expected_before:
            # Compliance: reward
            current_rep = min(1.0, current_rep + self.reputation_gain)
        elif was_violation:
            # Norm violation: penalise
            current_rep = max(0.0, current_rep - self.reputation_loss)

        self.reputation[agent_id] = current_rep
        self.reputation_last_seen[agent_id] = tick

    def get_expected_action(self, context: str) -> str | None:
        """Return the highest-frequency action for a context.

        Returns None when no norm data exists for the context.
        """
        context_norms = self.norms.get(context)
        if not context_norms:
            return None
        return max(context_norms, key=lambda a: context_norms[a])

    def is_violation(self, context: str, action: str) -> bool:
        """True when an action's frequency is below violation_threshold.

        Returns False when no norm data exists — unknown actions aren't
        violations until a norm is established.
        """
        context_norms = self.norms.get(context)
        if not context_norms or action not in context_norms:
            return False
        return context_norms[action] < self.violation_threshold

    def get_reputation(self, agent_id: str) -> float:
        """Return reputation score; 0.5 (neutral) for unknown agents."""
        return self.reputation.get(agent_id, 0.5)

    def get_confidence(self, context: str) -> float:
        """Confidence in the norms for a context, in [0, 1].

        Ramps linearly from 0 to 1 over 50 observations.
        """
        return min(1.0, self.observation_counts.get(context, 0) / 50.0)

    def update_conformity(self, sensation: Any) -> None:
        """Adjust conformity pressure based on current needs.

        Desperate agents (any need < 20) break norms to survive.
        Comfortable agents (all needs > 50) drift more conformist.
        Result is clamped to [0.1, 0.9].
        """
        needs = sensation.own_needs.values()
        if any(v < 20 for v in needs):
            self.conformity_pressure -= 0.02
        elif all(v > 50 for v in needs):
            self.conformity_pressure += 0.01

        self.conformity_pressure = max(0.1, min(0.9, self.conformity_pressure))

    def decay(self) -> None:
        """Prior-pull conformity pressure toward personality baseline.

        Uses the same exponential-approach formula as AffectiveState:
        pressure += (baseline - pressure) * decay_rate
        """
        self.conformity_pressure += (
            (self.conformity_baseline - self.conformity_pressure)
            * self.conformity_decay_rate
        )
        self.conformity_pressure = max(0.1, min(0.9, self.conformity_pressure))

    def evict_stale(self) -> None:
        """Evict entries that exceed capacity limits.

        Reputation: LRU by reputation_last_seen tick.
        Norms: evict context with fewest observations.
        """
        if len(self.reputation) > MAX_REPUTATION_ENTRIES:
            sorted_agents = sorted(
                self.reputation.keys(),
                key=lambda aid: self.reputation_last_seen.get(aid, 0),
            )
            to_remove = sorted_agents[: len(self.reputation) - MAX_REPUTATION_ENTRIES]
            for aid in to_remove:
                del self.reputation[aid]
                self.reputation_last_seen.pop(aid, None)

        if len(self.norms) > MAX_NORM_CONTEXTS:
            sorted_contexts = sorted(
                self.norms.keys(),
                key=lambda ctx: self.observation_counts.get(ctx, 0),
            )
            to_remove_ctx = sorted_contexts[: len(self.norms) - MAX_NORM_CONTEXTS]
            for ctx in to_remove_ctx:
                del self.norms[ctx]
                self.observation_counts.pop(ctx, None)

    # --- CognitiveState protocol ---

    def state_type(self) -> str:
        return "normative"

    def export_state(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "norms": {ctx: dict(actions) for ctx, actions in self.norms.items()},
            "observation_counts": dict(self.observation_counts),
            "reputation": dict(self.reputation),
            "reputation_last_seen": dict(self.reputation_last_seen),
            "conformity_pressure": self.conformity_pressure,
            "conformity_baseline": self.conformity_baseline,
            "learning_rate": self.learning_rate,
            "reputation_gain": self.reputation_gain,
            "reputation_loss": self.reputation_loss,
            "conformity_decay_rate": self.conformity_decay_rate,
            "violation_threshold": self.violation_threshold,
        }

    def import_state(self, data: dict[str, Any]) -> None:
        """Restore from a serialized dict."""
        self.norms = {
            ctx: dict(actions)
            for ctx, actions in data.get("norms", {}).items()
        }
        self.observation_counts = dict(data.get("observation_counts", {}))
        self.reputation = dict(data.get("reputation", {}))
        self.reputation_last_seen = dict(data.get("reputation_last_seen", {}))
        self.conformity_pressure = data.get("conformity_pressure", 0.5)
        self.conformity_baseline = data.get("conformity_baseline", 0.5)
        self.learning_rate = data.get("learning_rate", 0.02)
        self.reputation_gain = data.get("reputation_gain", 0.02)
        self.reputation_loss = data.get("reputation_loss", 0.05)
        self.conformity_decay_rate = data.get("conformity_decay_rate", 0.01)
        self.violation_threshold = data.get("violation_threshold", 0.2)
