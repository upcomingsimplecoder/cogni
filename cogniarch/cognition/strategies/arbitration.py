"""Arbitration protocol and implementations for ensemble decision-making.

The ensemble strategy runs N sub-modules in parallel, each producing a
candidate intention. The arbitrator resolves conflicts by selecting a winner.

Three built-in arbitrators:
- MajorityArbitrator: Group by goal, sum weight×confidence, pick majority
- ConfidenceArbitrator: Pick highest weight×confidence candidate
- ContextualArbitrator: Dynamically adjust weights by threat/opportunity/social context
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from cogniarch.awareness.types import Intention, Reflection, Sensation


@dataclass
class WeightedIntention:
    """A candidate intention with associated weight and source label."""

    intention: Intention
    weight: float
    source: str  # Sub-module name for debugging/trajectory


@runtime_checkable
class Arbitrator(Protocol):
    """Protocol for resolving conflicts between candidate intentions."""

    def resolve(
        self,
        candidates: list[WeightedIntention],
        sensation: Sensation,
        reflection: Reflection,
    ) -> WeightedIntention: ...


class MajorityArbitrator:
    """Group candidates by primary_goal, sum weight×confidence, pick majority.

    Tie-breaking: among candidates for the winning goal, pick highest confidence.
    Single candidate: returned directly (no voting needed).
    """

    def resolve(
        self,
        candidates: list[WeightedIntention],
        sensation: Sensation,
        reflection: Reflection,
    ) -> WeightedIntention:
        if len(candidates) == 1:
            return candidates[0]

        # Group by primary_goal, sum weighted confidence
        goal_scores: dict[str, float] = defaultdict(float)
        for c in candidates:
            goal_scores[c.intention.primary_goal] += c.weight * c.intention.confidence

        # Find winning goal
        winning_goal = max(goal_scores, key=lambda g: goal_scores[g])

        # Among candidates for that goal, pick highest confidence
        winners = [c for c in candidates if c.intention.primary_goal == winning_goal]
        return max(winners, key=lambda c: c.intention.confidence)


class ConfidenceArbitrator:
    """Pick the candidate with highest weight × confidence. Simplest arbitrator."""

    def resolve(
        self,
        candidates: list[WeightedIntention],
        sensation: Sensation,
        reflection: Reflection,
    ) -> WeightedIntention:
        return max(candidates, key=lambda c: c.weight * c.intention.confidence)


class ContextualArbitrator:
    """Dynamically adjust weights based on situation context, then pick highest.

    Weight adjustments:
    - High threat (> 0.6): safety actions (flee, rest) weighted 1.5x
    - High opportunity (> 0.6): resource actions (gather, explore) weighted 1.3x
    - Multiple visible agents (>= 2): social actions (socialize, share) weighted 1.2x
    """

    SAFETY_GOALS = frozenset({"flee", "rest"})
    RESOURCE_GOALS = frozenset(
        {"gather", "explore", "gather_opportunistic", "seek_hunger", "seek_thirst", "seek_energy"}
    )
    SOCIAL_GOALS = frozenset({"socialize", "share_resources"})

    def resolve(
        self,
        candidates: list[WeightedIntention],
        sensation: Sensation,
        reflection: Reflection,
    ) -> WeightedIntention:
        adjusted = []
        for c in candidates:
            w = c.weight
            goal = c.intention.primary_goal

            if reflection.threat_level > 0.6 and goal in self.SAFETY_GOALS:
                w *= 1.5
            if reflection.opportunity_score > 0.6 and goal in self.RESOURCE_GOALS:
                w *= 1.3
            if len(sensation.visible_agents) >= 2 and goal in self.SOCIAL_GOALS:
                w *= 1.2

            adjusted.append(WeightedIntention(c.intention, w, c.source))

        return max(adjusted, key=lambda c: c.weight * c.intention.confidence)
