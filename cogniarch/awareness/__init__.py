"""Awareness system: Sensation-Reflection-Intention-Expression loop."""

from cogniarch.awareness.architecture import (
    CognitiveArchitecture,
    build_awareness_loop,
    get_architectures,
)
from cogniarch.awareness.protocols import (
    DeliberationStrategy,
    EvaluationStrategy,
    PerceptionStrategy,
)
from cogniarch.awareness.reflection import ReflectionModule
from cogniarch.awareness.sensation import SensationModule
from cogniarch.awareness.types import (
    AgentSummary,
    Expression,
    Intention,
    InteractionOutcome,
    Reflection,
    Sensation,
    TileSummary,
)

__all__ = [
    "Sensation",
    "Reflection",
    "Intention",
    "Expression",
    "TileSummary",
    "AgentSummary",
    "InteractionOutcome",
    "SensationModule",
    "ReflectionModule",
    "PerceptionStrategy",
    "EvaluationStrategy",
    "DeliberationStrategy",
    "CognitiveArchitecture",
    "build_awareness_loop",
    "get_architectures",
]
