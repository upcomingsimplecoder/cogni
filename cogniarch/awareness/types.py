"""Data types for the Sensation-Reflection-Intention-Expression awareness loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TileSummary:
    """Compressed tile info for agent perception."""

    x: int
    y: int
    tile_type: str
    resources: list[tuple[str, int]]  # (kind, quantity)
    occupants: list[object] = field(default_factory=list)  # AgentIDs


@dataclass
class AgentSummary:
    """What one agent can observe about another."""

    agent_id: object  # AgentID
    position: tuple[int, int]
    apparent_health: str  # "healthy", "injured", "critical"
    is_carrying_items: bool
    last_action: str = ""  # What they did last tick
    last_action_target: object = None  # Who they targeted


@dataclass
class ClusterContext:
    """An observed spatial cluster of agents."""

    center: tuple[float, float]
    agent_ids: list[object]
    duration: int
    distance_to_me: float


@dataclass
class TerritoryContext:
    """An observed territory claim."""

    owner_id: object
    center: tuple[float, float]
    radius: float
    is_mine: bool
    am_inside: bool
    threat_count: int


@dataclass
class NetworkContext:
    """An observed sharing network."""

    partner_ids: list[object]
    exchange_count: int
    am_member: bool


@dataclass
class SpecializationContext:
    """An observed agent specialization."""

    agent_id: object
    category: str
    ratio: float
    is_me: bool


@dataclass
class EmergentContext:
    """Perceived emergent patterns from the agent's perspective.

    Assembled by SensationModule from recent EmergentEvents and memory.
    """

    nearby_clusters: list[ClusterContext] = field(default_factory=list)
    active_territories: list[TerritoryContext] = field(default_factory=list)
    sharing_networks: list[NetworkContext] = field(default_factory=list)
    nearby_specializations: list[SpecializationContext] = field(default_factory=list)

    # Convenience booleans
    am_in_cluster: bool = False
    am_in_foreign_territory: bool = False
    am_territorial: bool = False
    am_in_sharing_network: bool = False

    # Summary scores [0-1] for strategies that want simple signals
    social_density: float = 0.0
    territorial_pressure: float = 0.0
    cooperation_signal: float = 0.0


@dataclass
class Sensation:
    """What the agent perceives this tick.

    Assembled by the SensationModule from world state.
    """

    tick: int
    own_needs: dict[str, float]
    own_position: tuple[int, int]
    own_inventory: dict[str, int]
    visible_tiles: list[TileSummary]
    visible_agents: list[AgentSummary]
    incoming_messages: list[Any] = field(default_factory=list)  # Message objects
    time_of_day: str = "day"
    own_traits: dict[str, float] = field(default_factory=dict)
    emergent_context: EmergentContext = field(default_factory=EmergentContext)


@dataclass
class InteractionOutcome:
    """Result of a past interaction with another agent."""

    other_agent_id: object  # AgentID
    tick: int
    was_positive: bool
    interaction_type: str  # "trade", "shared_info", "attacked", "was_helped"


@dataclass
class Reflection:
    """Agent's evaluation of recent experience."""

    last_action_succeeded: bool
    need_trends: dict[str, str]  # "hunger": "declining" / "stable" / "improving"
    recent_interaction_outcomes: list[InteractionOutcome] = field(default_factory=list)
    threat_level: float = 0.0  # 0-1
    opportunity_score: float = 0.0  # 0-1

    # Situational affordances: architecture-computed perception of action opportunities.
    # Range [0, 1]. Default 0.5 = neutral (reactive architecture baseline).
    # Base ReflectionModule computes from Sensation; architecture variants override.
    combat_affordance: float = 0.5  # Perceived winnable fight opportunity
    sharing_affordance: float = 0.5  # Perceived sharing opportunity
    social_affordance: float = 0.5  # Perceived socializing opportunity
    rest_affordance: float = 0.5  # Perceived safety to rest
    explore_affordance: float = 0.5  # Perceived exploration value
    urgency_modifier: float = 0.0  # Architecture bias on need urgency [-0.3, 0.3]

    # Optional: Bayesian metadata (set by BayesianEvaluation, read by BayesianStrategy).
    # None for non-Bayesian architectures. No impact on existing code.
    belief_entropy: float | None = None  # Overall belief uncertainty [0-1]
    threat_variance: float | None = None  # Variance in hostility assessments

    # Optional: Affective metadata (set by AffectiveEvaluation, read by AffectiveStrategy).
    # None for non-affective architectures. No impact on existing code.
    emotional_valence: float | None = None  # Derived mood [-0.5, 1.0]
    regulation_level: float | None = None   # Current regulation capacity [0, 1]

    # Optional: Normative metadata (set by NormativeEvaluation, read by NormativeStrategy).
    # None for non-normative architectures. No impact on existing code.
    norm_conformity: float | None = None        # Current conformity pressure [0, 1]
    norm_violation_observed: bool | None = None  # Were norm violations seen this tick?
    norm_expected_action: str | None = None      # Norm-expected action for current context
    norm_confidence: float | None = None         # Confidence in the norm [0, 1]


@dataclass
class Intention:
    """Agent's current goals and plan. Short-term: 1-5 tick horizon."""

    primary_goal: str  # "satisfy_hunger", "explore", "trade", "flee"
    target_position: tuple[int, int] | None = None
    target_agent_id: object | None = None  # AgentID
    planned_actions: list[str] = field(default_factory=list)
    confidence: float = 0.5  # 0-1


@dataclass
class Expression:
    """Agent's chosen output: action + optional message.

    This is what the awareness loop produces each tick.
    """

    action: Any  # Action object from simulation.actions
    message: Any | None = None  # Message object from communication.protocol
    internal_monologue: str = ""  # For visualization / debugging
