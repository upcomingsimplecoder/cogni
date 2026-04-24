"""Affective state using the Functional Triad emotion model.

Three dimensions, each mapped 1:1 to an affordance cluster:
- threat_sensitivity → threat_level, flee behavior
- reward_sensitivity → explore_affordance, opportunity_score
- social_bonding → sharing_affordance, social_affordance

Regulation capacity is a depletable resource that affects decay rate.
Emotions decay toward personality-derived baselines (prior-pull pattern).

Implements the CognitiveState protocol for registry storage and
checkpoint serialization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# Event → (dimension, delta) mappings
_EVENT_DELTAS: dict[str, list[tuple[str, float]]] = {
    "attacked": [("threat_sensitivity", 0.3), ("social_bonding", -0.1)],
    "attack_succeeded": [("threat_sensitivity", -0.1), ("reward_sensitivity", 0.1)],
    "attack_failed": [("threat_sensitivity", 0.2), ("reward_sensitivity", -0.1)],
    "witnessed_suffering": [("threat_sensitivity", 0.2), ("social_bonding", -0.05)],
    "fled": [("threat_sensitivity", 0.1)],
    "found_resources": [("reward_sensitivity", 0.15)],
    "explored_nothing": [("reward_sensitivity", -0.05)],
    "shared": [("reward_sensitivity", 0.05), ("social_bonding", 0.2)],
    "received": [("reward_sensitivity", 0.1), ("social_bonding", 0.15)],
    "rejected": [("reward_sensitivity", -0.05), ("social_bonding", -0.1)],
    "socialized": [("social_bonding", 0.1)],
    "needs_critical": [("threat_sensitivity", 0.1), ("reward_sensitivity", -0.1)],
    "rested": [("threat_sensitivity", -0.05), ("reward_sensitivity", 0.05)],
    "nothing_happened": [("reward_sensitivity", -0.02), ("social_bonding", -0.01)],
}


@dataclass
class AffectiveState:
    """Per-agent emotional state using the Functional Triad model."""

    # Core dimensions [0.0, 1.0]
    threat_sensitivity: float = 0.1
    reward_sensitivity: float = 0.3
    social_bonding: float = 0.2

    # Regulation — depletable resource [0.0, 1.0]
    regulation_capacity: float = 1.0

    # Personality-derived baselines (decay targets)
    threat_baseline: float = 0.1
    reward_baseline: float = 0.3
    social_baseline: float = 0.2

    # Config
    base_decay_rate: float = 0.03
    regulation_depletion_rate: float = 0.1
    regulation_recovery_rate: float = 0.005

    def init_baselines(self, traits: dict[str, float]) -> None:
        """Set emotional baselines from personality traits."""
        risk_tol = traits.get("risk_tolerance", 0.5)
        curiosity = traits.get("curiosity", 0.5)
        cooperation = traits.get("cooperation_tendency", 0.5)

        self.threat_baseline = 0.3 * (1 - risk_tol)
        self.reward_baseline = 0.2 + 0.2 * curiosity
        self.social_baseline = 0.1 + 0.2 * cooperation

        self.threat_sensitivity = self.threat_baseline
        self.reward_sensitivity = self.reward_baseline
        self.social_bonding = self.social_baseline

    def update_from_events(self, events: list[str]) -> None:
        """Apply emotion deltas from tick events. Regulation depletes proportionally."""
        total_depletion = 0.0

        for event in events:
            deltas = _EVENT_DELTAS.get(event, [])
            for dimension, delta in deltas:
                current = getattr(self, dimension)
                new_val = max(0.0, min(1.0, current + delta))
                setattr(self, dimension, new_val)
                total_depletion += abs(delta) * self.regulation_depletion_rate

        self.regulation_capacity -= total_depletion
        self.regulation_capacity += self.regulation_recovery_rate
        self.regulation_capacity = max(0.0, min(1.0, self.regulation_capacity))

    def decay(self) -> None:
        """Pull emotions toward personality baselines. Regulation modulates rate."""
        effective_decay = self.base_decay_rate * (0.5 + self.regulation_capacity * 0.5)

        self.threat_sensitivity += (self.threat_baseline - self.threat_sensitivity) * effective_decay
        self.reward_sensitivity += (self.reward_baseline - self.reward_sensitivity) * effective_decay
        self.social_bonding += (self.social_baseline - self.social_bonding) * effective_decay

    def compute_valence(self) -> float:
        """Derived mood signal: (reward + social - threat) / 2."""
        return (self.reward_sensitivity + self.social_bonding - self.threat_sensitivity) / 2.0

    # --- CognitiveState protocol ---

    def state_type(self) -> str:
        return "affective"

    def export_state(self) -> dict[str, Any]:
        return {
            "threat_sensitivity": self.threat_sensitivity,
            "reward_sensitivity": self.reward_sensitivity,
            "social_bonding": self.social_bonding,
            "regulation_capacity": self.regulation_capacity,
            "threat_baseline": self.threat_baseline,
            "reward_baseline": self.reward_baseline,
            "social_baseline": self.social_baseline,
            "base_decay_rate": self.base_decay_rate,
            "regulation_depletion_rate": self.regulation_depletion_rate,
            "regulation_recovery_rate": self.regulation_recovery_rate,
        }

    def import_state(self, data: dict[str, Any]) -> None:
        self.threat_sensitivity = data.get("threat_sensitivity", 0.1)
        self.reward_sensitivity = data.get("reward_sensitivity", 0.3)
        self.social_bonding = data.get("social_bonding", 0.2)
        self.regulation_capacity = data.get("regulation_capacity", 1.0)
        self.threat_baseline = data.get("threat_baseline", 0.1)
        self.reward_baseline = data.get("reward_baseline", 0.3)
        self.social_baseline = data.get("social_baseline", 0.2)
        self.base_decay_rate = data.get("base_decay_rate", 0.03)
        self.regulation_depletion_rate = data.get("regulation_depletion_rate", 0.1)
        self.regulation_recovery_rate = data.get("regulation_recovery_rate", 0.005)
