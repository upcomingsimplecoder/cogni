"""Adaptive decision thresholds for PersonalityStrategy.

Each threshold controls when a personality-driven action fires.
Thresholds are mutable: they persist across checkpoints, inherit
during reproduction with mutation, and (in Phase 0C) learn from experience.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DecisionThresholds:
    """Mutable decision boundaries for PersonalityStrategy.

    Each threshold is compared against a personality trait value.
    Lower threshold = action fires more easily.
    """

    flee_threat: float = 0.5
    attack_aggression: float = 0.7
    share_generosity: float = 0.4
    socialize_threshold: float = 0.5
    explore_curiosity: float = 0.6

    # Learning state (Phase 0C will use these)
    _attempt_counts: dict[str, int] = field(default_factory=dict, repr=False)

    # Map from action type to threshold field name
    THRESHOLD_MAP: dict[str, str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.THRESHOLD_MAP = {
            "flee": "flee_threat",
            "attack": "attack_aggression",
            "share": "share_generosity",
            "socialize": "socialize_threshold",
            "explore": "explore_curiosity",
        }

    def export_state(self) -> dict[str, Any]:
        """Export threshold values for serialization."""
        return {
            "flee_threat": self.flee_threat,
            "attack_aggression": self.attack_aggression,
            "share_generosity": self.share_generosity,
            "socialize_threshold": self.socialize_threshold,
            "explore_curiosity": self.explore_curiosity,
            "attempt_counts": dict(self._attempt_counts),
        }

    def import_state(self, data: dict) -> None:
        """Restore threshold values from serialized data."""
        self.flee_threat = data.get("flee_threat", 0.5)
        self.attack_aggression = data.get("attack_aggression", 0.7)
        self.share_generosity = data.get("share_generosity", 0.4)
        self.socialize_threshold = data.get("socialize_threshold", 0.5)
        self.explore_curiosity = data.get("explore_curiosity", 0.6)
        self._attempt_counts = data.get("attempt_counts", {})

    def inherit(
        self, mutation_rate: float = 0.05, mutation_std: float = 0.05
    ) -> DecisionThresholds:
        """Create offspring thresholds with Gaussian mutation.

        Args:
            mutation_rate: Probability of mutating each threshold
            mutation_std: Standard deviation of mutation

        Returns:
            New DecisionThresholds with inherited (possibly mutated) values
        """
        child = DecisionThresholds(
            flee_threat=self.flee_threat,
            attack_aggression=self.attack_aggression,
            share_generosity=self.share_generosity,
            socialize_threshold=self.socialize_threshold,
            explore_curiosity=self.explore_curiosity,
        )
        for attr in (
            "flee_threat",
            "attack_aggression",
            "share_generosity",
            "socialize_threshold",
            "explore_curiosity",
        ):
            if random.random() < mutation_rate:
                current = getattr(child, attr)
                mutated = current + random.gauss(0, mutation_std)
                setattr(child, attr, max(0.1, min(0.95, mutated)))
        return child
