"""CognitiveState protocol: interface for persistent per-agent cognitive state.

All new cognitive architectures (Bayesian, Affective, Normative) implement this
protocol. State is stored in AgentRegistry and serialized by StateSerializer.
Follows the same pattern as Memory (episodic + social).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CognitiveState(Protocol):
    """Protocol for persistent per-agent cognitive state.

    Implementations must support:
    - export_state(): Serialize to JSON-compatible dict
    - import_state(): Restore from serialized dict
    - state_type(): Return a string key (e.g., "bayesian", "affective")
    """

    def export_state(self) -> dict[str, Any]: ...

    def import_state(self, data: dict[str, Any]) -> None: ...

    def state_type(self) -> str: ...
