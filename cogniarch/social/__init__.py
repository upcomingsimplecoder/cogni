"""Dynamic team formation and coalition management.

This package implements multi-agent coalition mechanics:
- Coalition: Groups with shared goals and role assignments
- CoalitionManager: Creation, membership, and lifecycle tracking
- CoalitionFormation: Decision logic for proposing and joining coalitions
- CoalitionCoordinator: Role assignment and coordinated action suggestions
- DissolutionDetector: Monitors cohesion and triggers coalition breakup
"""

from __future__ import annotations

from cogniarch.social.coalition import Coalition, CoalitionManager
from cogniarch.social.coordination import CoalitionCoordinator
from cogniarch.social.dissolution import DissolutionDetector
from cogniarch.social.formation import CoalitionFormation

__all__ = [
    "Coalition",
    "CoalitionManager",
    "CoalitionFormation",
    "CoalitionCoordinator",
    "DissolutionDetector",
]
