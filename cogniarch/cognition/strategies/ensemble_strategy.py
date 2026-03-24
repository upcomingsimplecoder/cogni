"""Ensemble strategy: runs N full cognitive pipelines and arbitrates.

Each sub-module has its own evaluation + strategy pair. Sub-evaluations
create their own cognitive states in the registry (BeliefState, AffectiveState,
NormState). The arbitrator resolves conflicts between candidate intentions.

Inherits from PersonalityStrategy for express() and helper methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cogniarch.awareness.types import Intention, Reflection, Sensation
from cogniarch.cognition.strategies.arbitration import (
    Arbitrator,
    MajorityArbitrator,
    WeightedIntention,
)
from cogniarch.cognition.strategies.personality import PersonalityStrategy

if TYPE_CHECKING:
    from cogniarch.awareness.protocols import EvaluationStrategy
    from cogniarch.cognition.strategies.base import DecisionStrategy


@dataclass
class SubModule:
    """One cognitive sub-module: evaluation + strategy pair."""

    name: str
    evaluation: Any  # EvaluationStrategy — perceive → sub-reflection
    strategy: Any  # DecisionStrategy — sub-reflection → sub-intention


class EnsembleStrategy(PersonalityStrategy):
    """Runs N cognitive sub-modules and arbitrates between their intentions.

    Each sub-module has its own evaluation (which creates its own cognitive
    state in the registry) and its own strategy. The arbitrator picks the
    winning intention.

    Requires set_context(agent, engine) to be called before form_intention().
    AwarenessLoop.tick() calls this automatically on every tick.
    """

    def __init__(
        self,
        sub_modules: list[SubModule] | None = None,
        arbitrator: Arbitrator | None = None,
        weights: list[float] | None = None,
        thresholds: Any = None,
    ) -> None:
        super().__init__(thresholds=thresholds)
        self.sub_modules: list[SubModule] = sub_modules or []
        self.arbitrator: Arbitrator = arbitrator or MajorityArbitrator()
        self.weights: list[float] = weights if weights is not None else [1.0] * len(self.sub_modules)
        self._agent: Any = None
        self._engine: Any = None

    def set_context(self, agent: Any, engine: Any) -> None:
        """Provide agent/engine refs for sub-evaluations.

        Called by AwarenessLoop.tick() before form_intention() so that each
        sub-module's evaluation can access world state and the registry.
        """
        self._agent = agent
        self._engine = engine

    def form_intention(self, sensation: Sensation, reflection: Reflection) -> Intention:
        """Run all sub-modules in sequence and arbitrate between their intentions.

        Each sub-module runs its own evaluation to produce an architecture-specific
        reflection, then its own strategy to produce a candidate intention. The
        arbitrator resolves conflicts between all candidates and returns one winner.

        Falls back to PersonalityStrategy if no sub-modules are configured.
        """
        if not self.sub_modules:
            return super().form_intention(sensation, reflection)

        candidates: list[WeightedIntention] = []
        for module, weight in zip(self.sub_modules, self.weights):
            # Run sub-evaluation if agent/engine context is available
            if self._agent is not None and self._engine is not None:
                sub_reflection = module.evaluation.evaluate(
                    self._agent, self._engine, sensation
                )
            else:
                # Context not set — degrade gracefully using the shared reflection
                sub_reflection = reflection

            sub_intention = module.strategy.form_intention(sensation, sub_reflection)
            candidates.append(
                WeightedIntention(
                    intention=sub_intention,
                    weight=weight,
                    source=module.name,
                )
            )

        winner = self.arbitrator.resolve(candidates, sensation, reflection)
        return winner.intention
