"""Agent registry: manages agent lifecycle (spawn, death, lookup)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cogniarch.agents.identity import AgentID, AgentProfile
from cogniarch.simulation.entities import Agent

if TYPE_CHECKING:
    from cogniarch.simulation.engine import SimulationEngine


class AgentRegistry:
    """Manages agent lifecycle: spawn, death, lookup.

    Single source of truth for all agents in the simulation.
    """

    def __init__(self, engine: SimulationEngine):
        self._engine = engine
        self._agents: dict[AgentID, Agent] = {}
        self._dead: dict[AgentID, Agent] = {}
        self._awareness_loops: dict[AgentID, Any] = {}  # AwarenessLoop
        self._memories: dict[AgentID, tuple[Any, Any]] = {}  # (EpisodicMemory, SocialMemory)
        self._planners: dict[AgentID, Any] = {}  # HierarchicalPlanner
        self._death_causes: dict[AgentID, str] = {}
        self._cognitive_states: dict[AgentID, dict[str, Any]] = {}

    def spawn(
        self,
        profile: AgentProfile,
        x: int,
        y: int,
        color: str = "white",
    ) -> Agent:
        """Spawn a new agent at the given position.

        Validates spawn position is not water and not out of bounds.
        """
        from cogniarch.simulation.world import TileType

        tile = self._engine.world.get_tile(x, y)
        if tile is None:
            raise ValueError(f"Cannot spawn agent at ({x}, {y}): out of bounds")
        if tile.type == TileType.WATER:
            raise ValueError(f"Cannot spawn agent at ({x}, {y}): water tile")

        agent = Agent(
            x=x,
            y=y,
            agent_id=profile.agent_id,
            profile=profile,
            color=color,
        )
        self._agents[profile.agent_id] = agent
        self._engine.world.place_agent(profile.agent_id, (x, y))
        return agent

    def kill(self, agent_id: AgentID, cause: str = "unknown") -> None:
        """Remove agent from living registry, move to dead."""
        if agent_id in self._agents:
            agent = self._agents.pop(agent_id)
            agent.die()
            self._dead[agent_id] = agent
            self._death_causes[agent_id] = cause
            self._engine.world.remove_agent(agent_id, (agent.x, agent.y))

    def get(self, agent_id: AgentID | object) -> Agent | None:
        """Look up a living agent by ID."""
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            return self._agents.get(agent_id)
        return None

    def living_agents(self) -> list[Agent]:
        """All living agents, in spawn order."""
        return list(self._agents.values())

    def all_agents(self) -> list[Agent]:
        """All agents including dead (for history/metrics)."""
        return list(self._agents.values()) + list(self._dead.values())

    def register_awareness_loop(self, agent_id: AgentID, loop: Any) -> None:
        """Register an awareness loop for an agent."""
        self._awareness_loops[agent_id] = loop

    def get_awareness_loop(self, agent_id: AgentID | object) -> Any | None:
        """Get the awareness loop for an agent."""
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            return self._awareness_loops.get(agent_id)
        return None

    def register_memory(self, agent_id: AgentID, episodic: Any, social: Any) -> None:
        """Register memory systems for an agent."""
        self._memories[agent_id] = (episodic, social)

    def get_memory(self, agent_id: AgentID | object) -> tuple[Any, Any] | None:
        """Get (episodic, social) memory for an agent. Returns None if not registered."""
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            return self._memories.get(agent_id)
        return None

    def register_planner(self, agent_id: AgentID, planner: Any) -> None:
        """Register a planner for an agent."""
        self._planners[agent_id] = planner

    def get_planner(self, agent_id: AgentID | object) -> Any | None:
        """Get the planner for an agent. Returns None if not registered."""
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            return self._planners.get(agent_id)
        return None

    def register_cognitive_state(self, agent_id: AgentID, state_type: str, state: Any) -> None:
        """Register a cognitive state for an agent.

        Args:
            agent_id: Agent to register state for
            state_type: Key identifying the state type (e.g., "bayesian")
            state: CognitiveState instance
        """
        if agent_id not in self._cognitive_states:
            self._cognitive_states[agent_id] = {}
        self._cognitive_states[agent_id][state_type] = state

    def get_cognitive_state(self, agent_id: AgentID | object, state_type: str) -> Any | None:
        """Get a cognitive state by type for an agent.

        Returns None if agent has no state of this type registered.
        """
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            states = self._cognitive_states.get(agent_id)
            if states is not None:
                return states.get(state_type)
        return None

    def get_all_cognitive_states(self, agent_id: AgentID | object) -> dict[str, Any]:
        """Get all cognitive states for an agent.

        Returns empty dict if no states registered.
        """
        from cogniarch.agents.identity import AgentID as AgentIDClass

        if isinstance(agent_id, AgentIDClass):
            return dict(self._cognitive_states.get(agent_id, {}))
        return {}

    def death_cause(self, agent_id: AgentID) -> str:
        """Get the cause of death for a dead agent."""
        return self._death_causes.get(agent_id, "unknown")

    @property
    def count_living(self) -> int:
        return len(self._agents)

    @property
    def count_dead(self) -> int:
        return len(self._dead)
