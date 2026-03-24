"""Cognitive architecture registry: named configurations of SRIE pipeline components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cogniarch.awareness.deliberation import (
    ConsensusDeliberation,
    EmotionalRegulation,
    NormDeliberation,
    ThresholdDeliberation,
    UncertaintyDeliberation,
)
from cogniarch.awareness.protocols import (
    DeliberationStrategy,
    EvaluationStrategy,
    PerceptionStrategy,
)
from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.reflection_variants import (
    AdaptiveEvaluation,
    OptimisticReflection,
    PessimisticReflection,
    SocialReflection,
)
from cogniarch.awareness.sensation import SensationModule

if TYPE_CHECKING:
    from cogniarch.awareness.loop import AwarenessLoop
    from cogniarch.simulation.entities import Agent


@dataclass
class CognitiveArchitecture:
    """Named configuration of SRIE pipeline components."""

    name: str
    perception: PerceptionStrategy
    evaluation: EvaluationStrategy
    deliberation: DeliberationStrategy | None
    strategy_factory: type  # Class that creates DecisionStrategy (e.g., PersonalityStrategy)
    description: str = ""


def _build_architectures() -> dict[str, CognitiveArchitecture]:
    """Build the registry of pre-configured architectures.

    Import PersonalityStrategy here to avoid circular imports.
    """
    from cogniarch.awareness.affective_reflection import AffectiveEvaluation
    from cogniarch.awareness.bayesian_reflection import BayesianEvaluation
    from cogniarch.awareness.normative_reflection import NormativeEvaluation
    from cogniarch.cognition.strategies.affective_strategy import AffectiveStrategy
    from cogniarch.cognition.strategies.bayesian_strategy import BayesianStrategy
    from cogniarch.cognition.strategies.normative_strategy import NormativeStrategy
    from cogniarch.cognition.strategies.arbitration import ContextualArbitrator, MajorityArbitrator
    from cogniarch.cognition.strategies.ensemble_strategy import EnsembleStrategy, SubModule
    from cogniarch.cognition.strategies.architecture_strategies import (
        AdaptiveResponseStrategy,
        CautiousStrategy,
        DualProcessStrategy,
        MetacognitiveMonitorStrategy,
        OptimisticStrategy,
        ReactiveStrategy,
        SocialPriorityStrategy,
    )
    from cogniarch.cognition.strategies.emergence_strategy import EmergenceAwareStrategy
    from cogniarch.cognition.strategies.mimetic import MimeticStrategy
    from cogniarch.cognition.strategies.planning import PlanningStrategy
    from cogniarch.cognition.strategies.quarantine import QuarantineStrategy

    return {
        "reactive": CognitiveArchitecture(
            name="reactive",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=None,
            strategy_factory=ReactiveStrategy,
            description="System 1 only. Fast reactive decisions.",
        ),
        "cautious": CognitiveArchitecture(
            name="cautious",
            perception=SensationModule(),
            evaluation=PessimisticReflection(),
            deliberation=ThresholdDeliberation(threat_threshold=0.5),
            strategy_factory=CautiousStrategy,
            description="Pessimistic + low escalation threshold. Careful.",
        ),
        "optimistic": CognitiveArchitecture(
            name="optimistic",
            perception=SensationModule(),
            evaluation=OptimisticReflection(),
            deliberation=None,
            strategy_factory=OptimisticStrategy,
            description="Optimistic evaluation. Takes more risks.",
        ),
        "social": CognitiveArchitecture(
            name="social",
            perception=SensationModule(),
            evaluation=SocialReflection(),
            deliberation=ConsensusDeliberation(),
            strategy_factory=SocialPriorityStrategy,
            description="Social-first evaluation. Group-oriented.",
        ),
        "dual_process": CognitiveArchitecture(
            name="dual_process",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=ThresholdDeliberation(),
            strategy_factory=DualProcessStrategy,
            description="System 1/2 with threat-based escalation.",
        ),
        "planning": CognitiveArchitecture(
            name="planning",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=ThresholdDeliberation(),
            strategy_factory=PlanningStrategy,
            description="Multi-tick hierarchical planning with goal pursuit.",
        ),
        "metacognitive": CognitiveArchitecture(
            name="metacognitive",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=ThresholdDeliberation(),
            strategy_factory=MetacognitiveMonitorStrategy,
            description="Full System 1/2 with metacognitive monitoring and control.",
        ),
        "adaptive": CognitiveArchitecture(
            name="adaptive",
            perception=SensationModule(),
            evaluation=AdaptiveEvaluation(),
            deliberation=None,
            strategy_factory=AdaptiveResponseStrategy,
            description=(
                "Switches between optimistic and pessimistic evaluation "
                "based on threat history."
            ),
        ),
        "mimetic": CognitiveArchitecture(
            name="mimetic",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=None,
            strategy_factory=MimeticStrategy,
            description="Copies healthiest neighbor's action. Social learning through imitation.",
        ),
        "quarantine": CognitiveArchitecture(
            name="quarantine",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=None,
            strategy_factory=QuarantineStrategy,
            description="Blacklists aggressive agents and maintains safe distance.",
        ),
        "emergence_aware": CognitiveArchitecture(
            name="emergence_aware",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=ThresholdDeliberation(threat_threshold=0.6),
            strategy_factory=EmergenceAwareStrategy,
            description="Emergence-aware: perceives and responds to emergent patterns.",
        ),
        "bayesian": CognitiveArchitecture(
            name="bayesian",
            perception=SensationModule(),
            evaluation=BayesianEvaluation(prior_alpha=1.0, prior_beta=1.0, decay_rate=0.01),
            deliberation=UncertaintyDeliberation(entropy_threshold=0.7),
            strategy_factory=BayesianStrategy,
            description="Bayesian belief updating with uncertainty-driven exploration.",
        ),
        "affective": CognitiveArchitecture(
            name="affective",
            perception=SensationModule(),
            evaluation=AffectiveEvaluation(),
            deliberation=EmotionalRegulation(
                intensity_threshold=0.3,
                regulation_threshold=0.5,
            ),
            strategy_factory=AffectiveStrategy,
            description="Emotion-modulated cognition with regulation capacity and prior-pull decay.",
        ),
        "normative": CognitiveArchitecture(
            name="normative",
            perception=SensationModule(),
            evaluation=NormativeEvaluation(),
            deliberation=NormDeliberation(conformity_threshold=0.5),
            strategy_factory=NormativeStrategy,
            description="Frequency-based norm learning with reputation tracking and conformity pressure.",
        ),
        "ensemble_cognitive": CognitiveArchitecture(
            name="ensemble_cognitive",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=None,
            strategy_factory=lambda: EnsembleStrategy(
                sub_modules=[
                    SubModule(
                        "bayesian",
                        BayesianEvaluation(prior_alpha=1.0, prior_beta=1.0, decay_rate=0.01),
                        BayesianStrategy(),
                    ),
                    SubModule("affective", AffectiveEvaluation(), AffectiveStrategy()),
                    SubModule("normative", NormativeEvaluation(), NormativeStrategy()),
                ],
                arbitrator=ContextualArbitrator(),
            ),
            description="Full-pipeline ensemble: Bayesian + Affective + Normative with contextual arbitration.",
        ),
        "ensemble_balanced": CognitiveArchitecture(
            name="ensemble_balanced",
            perception=SensationModule(),
            evaluation=ReflectionModule(),
            deliberation=None,
            strategy_factory=lambda: EnsembleStrategy(
                sub_modules=[
                    SubModule("reactive", ReflectionModule(), ReactiveStrategy()),
                    SubModule("cautious", PessimisticReflection(), CautiousStrategy()),
                    SubModule("optimistic", OptimisticReflection(), OptimisticStrategy()),
                ],
                arbitrator=MajorityArbitrator(),
            ),
            description="Balanced ensemble: Reactive + Cautious + Optimistic with majority vote.",
        ),
    }


# Lazy initialization to avoid import issues
_ARCHITECTURES: dict[str, CognitiveArchitecture] | None = None


def get_architectures() -> dict[str, CognitiveArchitecture]:
    """Get the architecture registry, initializing it if needed."""
    global _ARCHITECTURES
    if _ARCHITECTURES is None:
        _ARCHITECTURES = _build_architectures()
    return _ARCHITECTURES


def build_awareness_loop(
    agent: Agent,
    architecture_name: str,
    strategy_override: Any | None = None,
    thresholds: Any | None = None,
) -> AwarenessLoop:
    """Create an AwarenessLoop from a named architecture.

    Args:
        agent: The agent to create the loop for
        architecture_name: Name of the architecture to use (e.g., "reactive", "cautious")
        strategy_override: Optional DecisionStrategy to use instead of the architecture's default
        thresholds: Optional DecisionThresholds to pass to PersonalityStrategy

    Returns:
        Configured AwarenessLoop instance
    """
    from cogniarch.awareness.loop import AwarenessLoop
    from cogniarch.cognition.strategies.personality import PersonalityStrategy

    architectures = get_architectures()

    # Check plugin registry for strategies not in built-in architectures
    if architecture_name not in architectures:
        from cogniarch.plugins.registry import PluginRegistry

        plugin_strategy = PluginRegistry.get_strategy(architecture_name)
        plugin_evaluation = PluginRegistry.get_evaluation(architecture_name)
        if plugin_strategy is not None:
            # Create architecture from plugin strategy
            strategy = plugin_strategy()
            evaluation = plugin_evaluation() if plugin_evaluation else ReflectionModule()
            return AwarenessLoop(
                agent=agent,
                strategy=strategy,
                perception=SensationModule(),
                evaluation=evaluation,
                deliberation=None,
            )

    if architecture_name not in architectures:
        raise ValueError(
            f"Unknown architecture: {architecture_name}. "
            f"Available: {', '.join(architectures.keys())}. "
            f"No matching plugin strategy found either."
        )

    arch = architectures[architecture_name]

    # Use override strategy if provided, otherwise create from factory
    if strategy_override is not None:
        strategy = strategy_override
    elif architecture_name == "planning":
        # Planning architecture needs a HierarchicalPlanner instance
        from cogniarch.planning.planner import HierarchicalPlanner

        planner = HierarchicalPlanner(agent_id=str(agent.agent_id))
        strategy = arch.strategy_factory(planner=planner)
    elif thresholds is not None and isinstance(arch.strategy_factory, type) and issubclass(arch.strategy_factory, PersonalityStrategy):
        strategy = arch.strategy_factory(thresholds=thresholds)
    else:
        strategy = arch.strategy_factory()

    return AwarenessLoop(
        agent=agent,
        strategy=strategy,
        perception=arch.perception,
        evaluation=arch.evaluation,
        deliberation=arch.deliberation,
    )


def unwrap_to_personality(strategy: Any) -> Any | None:
    """Recursively unwrap strategy wrappers to find PersonalityStrategy.

    Handles CulturallyModulatedStrategy, MetacognitiveStrategy, etc.

    Returns:
        PersonalityStrategy instance, or None if not found.
    """
    from cogniarch.cognition.strategies.personality import PersonalityStrategy

    if isinstance(strategy, PersonalityStrategy):
        return strategy
    for attr in ("_inner", "inner_strategy", "_active_strategy", "_fallback"):
        inner = getattr(strategy, attr, None)
        if inner is not None:
            result = unwrap_to_personality(inner)
            if result is not None:
                return result
    return None
