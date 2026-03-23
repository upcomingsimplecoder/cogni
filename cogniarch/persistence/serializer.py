"""State serialization: convert SimulationEngine to/from dict.

Handles full engine state including world, agents, memories, and awareness loops.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from cogniarch.errors import SerializationError

if TYPE_CHECKING:
    from cogniarch.agents.identity import AgentID
    from cogniarch.communication.mailbox import Mailbox
    from cogniarch.memory.episodic import EpisodicMemory
    from cogniarch.memory.social import SocialMemory
    from cogniarch.simulation.engine import SimulationEngine
    from cogniarch.simulation.entities import Agent


class StateSerializer:
    """Serialize and deserialize full simulation state."""

    SCHEMA_VERSION = 3

    def serialize(self, engine: SimulationEngine) -> dict:
        """Serialize full engine state to dict.

        Args:
            engine: The simulation engine to serialize

        Returns:
            Dictionary containing all engine state
        """
        # Store engine reference for _extract_thresholds
        self._engine = engine

        # Serialize world
        world_data = {
            "width": engine.world.width,
            "height": engine.world.height,
            "seed": engine.world.seed,
            "tiles": self._serialize_tiles(engine),
        }

        # Serialize agents (living + dead)
        living_agents = []
        for agent in engine.registry.living_agents():
            living_agents.append(self._serialize_agent(agent))

        dead_agents = []
        for agent in engine.registry._dead.values():
            dead_agents.append(self._serialize_agent(agent))

        death_causes = {
            str(agent_id): cause for agent_id, cause in engine.registry._death_causes.items()
        }

        agents_data = {
            "living": living_agents,
            "dead": dead_agents,
            "death_causes": death_causes,
        }

        # Serialize memories
        memories_data = {}
        for agent_id, (episodic, social) in engine.registry._memories.items():
            memories_data[str(agent_id)] = {
                "episodic": self._serialize_episodic_memory(episodic),
                "social": self._serialize_social_memory(social),
            }

        # Serialize emergence detector state (basic event counts)
        # Only serialize basic stats, not full tracking history
        emergence_data = {
            "event_count": engine.emergence_detector.event_count,
        }

        # Serialize mailbox histories
        mailboxes_data = {}
        for agent_id_obj, mailbox in engine.message_bus._mailboxes.items():
            mailboxes_data[str(agent_id_obj)] = self._serialize_mailbox(mailbox)

        # Serialize awareness loop SRIE caches
        awareness_loops_data = {}
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            if loop:
                cache = loop.srie_cache_to_dict()
                if cache is not None:
                    awareness_loops_data[str(agent.agent_id)] = cache

        # Serialize trait evolution history
        trait_evolution_data = {
            "history": engine.trait_evolution.export_history(),
        }

        # Serialize lineage tree (if available)
        lineage_data: dict[str, Any] = {"roots": [], "nodes": {}}
        if (
            engine.population_manager
            and hasattr(engine.population_manager, "lineage_tracker")
            and engine.population_manager.lineage_tracker
        ):
            lineage_data = engine.population_manager.lineage_tracker.export_tree()

        # Serialize effectiveness engine state (if available)
        effectiveness_data: dict[str, Any] = {
            "nudge_scores": [],
            "router_records": [],
            "classifier_records": [],
            "quality_scores": {},
            "classifier_accuracy": {},
        }
        if hasattr(engine, "effectiveness_engine") and engine.effectiveness_engine:
            effectiveness_data = engine.effectiveness_engine.export_state()

        # Serialize cultural engine state (if available)
        cultural_data: dict[str, Any] = {}
        if hasattr(engine, "cultural_engine") and engine.cultural_engine:
            cultural_data = engine.cultural_engine.export_state()

        # Serialize metacognition engine state (if available)
        metacognition_data: dict[str, Any] = {}
        if hasattr(engine, "metacognition_engine") and engine.metacognition_engine:
            metacognition_data = engine.metacognition_engine.export_state()

        # Serialize language engine state (if available)
        language_data: dict[str, Any] = {}
        if hasattr(engine, "language_engine") and engine.language_engine:
            language_data = engine.language_engine.export_state()

        # Serialize coalition manager state (if available)
        coalition_data: dict[str, Any] = {
            "coalitions": [],
            "agent_coalition": {},
            "pending": {},
            "history": [],
        }
        if hasattr(engine, "coalition_manager") and engine.coalition_manager:
            # Export coalition state manually since it doesn't have export_state
            coalition_data = {
                "coalitions": {
                    cid: {
                        "id": c.id,
                        "name": c.name,
                        "leader_id": c.leader_id,
                        "members": list(c.members),
                        "shared_goal": c.shared_goal,
                        "formation_tick": c.formation_tick,
                        "roles": c.roles.copy(),
                        "cohesion": c.cohesion,
                        "effectiveness": c.effectiveness,
                    }
                    for cid, c in engine.coalition_manager._coalitions.items()
                },
                "agent_coalition": engine.coalition_manager._agent_coalition.copy(),
                "pending": engine.coalition_manager._pending.copy(),
                "history": engine.coalition_manager._history.copy(),
            }

        # Serialize Theory of Mind state for each agent
        tom_data: dict[str, Any] = {}
        for agent in engine.registry.living_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            if loop:
                strategy = loop.strategy
                for _ in range(5):  # walk wrapper chain
                    if hasattr(strategy, "mind_state"):
                        tom_data[str(agent.agent_id)] = strategy.mind_state.export_state()
                        break
                    if hasattr(strategy, "inner_strategy"):
                        strategy = strategy.inner_strategy
                    elif hasattr(strategy, "_inner"):
                        strategy = strategy._inner
                    else:
                        break

        # Serialize cognitive states from registry
        cognitive_states_data: dict[str, Any] = {}
        for agent_id, states in engine.registry._cognitive_states.items():
            agent_states: dict[str, Any] = {}
            for state_type, state in states.items():
                if hasattr(state, "export_state"):
                    agent_states[state_type] = state.export_state()
            if agent_states:
                cognitive_states_data[str(agent_id)] = agent_states

        # Build full state
        return {
            "schema_version": self.SCHEMA_VERSION,
            "timestamp": datetime.now(UTC).isoformat(),
            "config": engine.config.model_dump(),
            "state": {
                "tick": engine.state.tick,
                "day": engine.state.day,
                "time_of_day": engine.state.time_of_day,
            },
            "world": world_data,
            "agents": agents_data,
            "memories": memories_data,
            "emergence": emergence_data,
            "mailboxes": mailboxes_data,
            "awareness_loops": awareness_loops_data,
            "trait_evolution": trait_evolution_data,
            "lineage": lineage_data,
            "effectiveness": effectiveness_data,
            "cultural": cultural_data,
            "metacognition": metacognition_data,
            "language": language_data,
            "coalitions": coalition_data,
            "theory_of_mind": tom_data,
            "cognitive_states": cognitive_states_data,
        }

    def deserialize(self, data: dict, config_override: dict | None = None) -> SimulationEngine:
        """Reconstruct engine from serialized dict.

        Args:
            data: Serialized state dictionary
            config_override: Optional config fields to override (for branching)

        Returns:
            Reconstructed SimulationEngine
        """
        # Validate schema version
        version = data.get("schema_version", 1)
        if version < self.SCHEMA_VERSION:
            from cogniarch.persistence.migration import SchemaMigration

            data = SchemaMigration.migrate(data)

        # Reconstruct config
        from cogniarch.config import SimulationConfig

        try:
            config_dict = data["config"].copy()
            if config_override:
                config_dict.update(config_override)
            config = SimulationConfig(**config_dict)
        except Exception as e:
            raise SerializationError(f"Failed to reconstruct config: {e}") from e

        # Create engine
        from cogniarch.simulation.engine import SimulationEngine

        engine = SimulationEngine(config)

        # Rebuild world tiles
        self._deserialize_tiles(engine, data["world"])

        # Spawn agents
        try:
            self._deserialize_agents(engine, data["agents"])
        except Exception as e:
            raise SerializationError(f"Failed to deserialize agents: {e}") from e

        # Rebuild memories
        self._deserialize_memories(engine, data["memories"])

        # Rebuild awareness loops for living agents
        self._rebuild_awareness_loops(engine)

        # Rewire all subsystems (cultural, metacognition, language, ToM, etc.)
        # This must happen AFTER _rebuild_awareness_loops but BEFORE restoring
        # subsystem state, so that the wrapper chain is rebuilt correctly
        try:
            engine.rewire_subsystems()
        except Exception as e:
            raise SerializationError(f"Failed to rewire subsystems: {e}") from e

        # Restore mailbox histories
        if "mailboxes" in data:
            self._deserialize_mailboxes(engine, data["mailboxes"])

        # Restore SRIE caches
        if "awareness_loops" in data:
            self._restore_srie_caches(engine, data["awareness_loops"])

        # Restore trait evolution history
        if "trait_evolution" in data:
            engine.trait_evolution.import_history(data["trait_evolution"].get("history", []))

        # Restore lineage tree
        if (
            "lineage" in data
            and data["lineage"].get("nodes")
            and engine.population_manager
            and hasattr(engine.population_manager, "lineage_tracker")
            and engine.population_manager.lineage_tracker
        ):
            engine.population_manager.lineage_tracker.import_tree(data["lineage"])

        # Restore effectiveness engine state
        if (
            "effectiveness" in data
            and hasattr(engine, "effectiveness_engine")
            and engine.effectiveness_engine
        ):
            engine.effectiveness_engine.import_state(data["effectiveness"])

        # Restore cultural engine state
        if (
            "cultural" in data
            and data["cultural"]
            and hasattr(engine, "cultural_engine")
            and engine.cultural_engine
        ):
            try:
                engine.cultural_engine.import_state(data["cultural"])
            except Exception as e:
                raise SerializationError(f"Failed to restore cultural engine state: {e}") from e

        # Restore metacognition engine state
        if (
            "metacognition" in data
            and data["metacognition"]
            and hasattr(engine, "metacognition_engine")
            and engine.metacognition_engine
        ):
            try:
                engine.metacognition_engine.import_state(data["metacognition"])
            except Exception as e:
                raise SerializationError(f"Failed to restore metacognition engine state: {e}") from e

        # Restore language engine state
        if (
            "language" in data
            and data["language"]
            and hasattr(engine, "language_engine")
            and engine.language_engine
        ):
            try:
                engine.language_engine.import_state(data["language"])
            except Exception as e:
                raise SerializationError(f"Failed to restore language engine state: {e}") from e

        # Restore coalition manager state
        if (
            "coalitions" in data
            and data["coalitions"]
            and hasattr(engine, "coalition_manager")
            and engine.coalition_manager
        ):
            try:
                from cogniarch.social.coalition import Coalition

                # Restore coalitions
                for cid, c_data in data["coalitions"].get("coalitions", {}).items():
                    coalition = Coalition(
                        id=c_data["id"],
                        name=c_data["name"],
                        leader_id=c_data["leader_id"],
                        members=set(c_data["members"]),
                        shared_goal=c_data["shared_goal"],
                        formation_tick=c_data["formation_tick"],
                        roles=c_data["roles"].copy(),
                        cohesion=c_data["cohesion"],
                        effectiveness=c_data["effectiveness"],
                    )
                    engine.coalition_manager._coalitions[cid] = coalition

                # Restore agent -> coalition mapping
                engine.coalition_manager._agent_coalition = data["coalitions"].get("agent_coalition", {}).copy()

                # Restore pending proposals
                engine.coalition_manager._pending = data["coalitions"].get("pending", {}).copy()

                # Restore history
                engine.coalition_manager._history = data["coalitions"].get("history", []).copy()
            except Exception as e:
                raise SerializationError(f"Failed to restore coalition manager state: {e}") from e

        # Restore Theory of Mind mental models
        if "theory_of_mind" in data and data["theory_of_mind"]:
            for agent in engine.registry.living_agents():
                agent_id_str = str(agent.agent_id)
                if agent_id_str in data["theory_of_mind"]:
                    loop = engine.registry.get_awareness_loop(agent.agent_id)
                    if loop:
                        strategy = loop.strategy
                        for _ in range(5):  # walk wrapper chain
                            if hasattr(strategy, "mind_state"):
                                strategy.mind_state.import_state(
                                    data["theory_of_mind"][agent_id_str]
                                )
                                break
                            if hasattr(strategy, "inner_strategy"):
                                strategy = strategy.inner_strategy
                            elif hasattr(strategy, "_inner"):
                                strategy = strategy._inner
                            else:
                                break

        # Restore cognitive states
        if "cognitive_states" in data:
            self._restore_cognitive_states(engine, data["cognitive_states"])

        # Restore simulation state
        engine.state.tick = data["state"]["tick"]
        engine.state.day = data["state"]["day"]
        engine.state.time_of_day = data["state"]["time_of_day"]

        # Restore emergence detector state (event count only — tracking state resets)
        # The detector's internal tracking (_active_clusters, _sharing_log, etc.)
        # is not serialized since it rebuilds naturally during simulation.

        return engine

    def _serialize_tiles(self, engine: SimulationEngine) -> list[list[dict]]:
        """Serialize world tiles as 2D array."""
        tiles = []
        for row in engine.world.tiles:
            tile_row = []
            for tile in row:
                tile_data = {
                    "type": tile.type.value,
                    "x": tile.x,
                    "y": tile.y,
                    "resources": [
                        {
                            "kind": res.kind,
                            "quantity": res.quantity,
                            "max_quantity": res.max_quantity,
                            "regen_rate": res.regen_rate,
                        }
                        for res in tile.resources
                    ],
                    "occupants": [str(occ) for occ in tile.occupants],
                }
                tile_row.append(tile_data)
            tiles.append(tile_row)
        return tiles

    def _deserialize_tiles(self, engine: SimulationEngine, world_data: dict) -> None:
        """Rebuild world tiles from serialized data."""
        from cogniarch.simulation.world import Resource, Tile, TileType

        tiles_data = world_data["tiles"]
        engine.world.tiles = []

        for row_data in tiles_data:
            row = []
            for tile_data in row_data:
                tile_type = TileType(tile_data["type"])
                tile = Tile(type=tile_type, x=tile_data["x"], y=tile_data["y"])

                # Restore resources
                for res_data in tile_data["resources"]:
                    resource = Resource(
                        kind=res_data["kind"],
                        quantity=res_data["quantity"],
                        max_quantity=res_data["max_quantity"],
                        regen_rate=res_data["regen_rate"],
                    )
                    tile.resources.append(resource)

                # Occupants will be restored when agents are spawned
                tile.occupants = set()

                row.append(tile)
            engine.world.tiles.append(row)

    def _serialize_agent(self, agent: Agent) -> dict:
        """Serialize a single agent."""
        agent_data = {
            "agent_id": str(agent.agent_id),
            "name": agent.profile.name if agent.profile else "agent",
            "archetype": agent.profile.archetype if agent.profile else "survivalist",
            "x": agent.x,
            "y": agent.y,
            "alive": agent.alive,
            "ticks_alive": agent.ticks_alive,
            "color": agent.color,
            "needs": {
                "hunger": agent.needs.hunger,
                "thirst": agent.needs.thirst,
                "energy": agent.needs.energy,
                "health": agent.needs.health,
                "temperature": agent.needs.temperature,
            },
            "inventory": dict(agent.inventory),
            "traits": (agent.profile.traits.as_dict() if agent.profile else {}),
        }

        # Serialize decision thresholds if available
        thresholds = self._extract_thresholds(agent)
        if thresholds is not None:
            agent_data["thresholds"] = thresholds.export_state()

        return agent_data

    def _extract_thresholds(self, agent: Agent) -> Any:
        """Extract DecisionThresholds from an agent's awareness loop strategy.

        Walks through strategy wrappers to find PersonalityStrategy's thresholds.
        Returns None if not found (e.g., dead agents without awareness loops).
        """
        from cogniarch.awareness.architecture import unwrap_to_personality

        # For living agents, check their awareness loop
        if hasattr(agent, "agent_id") and hasattr(self, "_engine") and self._engine:
            # Try to get the loop from the serializer's engine context
            # (set during serialize() via self._engine)
            loop = self._engine.registry.get_awareness_loop(agent.agent_id)
            if loop and loop.strategy:
                personality = unwrap_to_personality(loop.strategy)
                if personality and hasattr(personality, "thresholds"):
                    return personality.thresholds
        return None

    def _deserialize_agents(self, engine: SimulationEngine, agents_data: dict) -> None:
        """Spawn agents from serialized data."""
        from cogniarch.agents.identity import AgentID, AgentProfile, PersonalityTraits

        # Stash thresholds data for later use in _rebuild_awareness_loops
        self._agent_thresholds: dict[str, dict] = {}

        # Spawn living agents
        for agent_data in agents_data["living"]:
            # Capture thresholds if present
            if "thresholds" in agent_data:
                self._agent_thresholds[agent_data["agent_id"]] = agent_data["thresholds"]

            # Create profile
            agent_id_obj = AgentID(agent_data["agent_id"])
            traits = PersonalityTraits(**agent_data["traits"])
            profile = AgentProfile(
                agent_id=agent_id_obj,
                name=agent_data["name"],
                archetype=agent_data["archetype"],
                traits=traits,
            )

            # Spawn agent
            agent = engine.registry.spawn(
                profile,
                agent_data["x"],
                agent_data["y"],
                color=agent_data.get("color", "white"),
            )

            # Restore needs
            agent.needs.hunger = agent_data["needs"]["hunger"]
            agent.needs.thirst = agent_data["needs"]["thirst"]
            agent.needs.energy = agent_data["needs"]["energy"]
            agent.needs.health = agent_data["needs"]["health"]
            agent.needs.temperature = agent_data["needs"]["temperature"]

            # Restore inventory
            agent.inventory = agent_data["inventory"].copy()

            # Restore ticks_alive
            agent.ticks_alive = agent_data["ticks_alive"]

        # Restore dead agents
        for agent_data in agents_data["dead"]:
            # Create profile
            agent_id = AgentID(agent_data["agent_id"])
            traits = PersonalityTraits(**agent_data["traits"])
            profile = AgentProfile(
                agent_id=agent_id,
                name=agent_data["name"],
                archetype=agent_data["archetype"],
                traits=traits,
            )

            # Create agent manually (not spawned)
            from cogniarch.simulation.entities import Agent

            agent = Agent(
                x=agent_data["x"],
                y=agent_data["y"],
                agent_id=agent_id,
                profile=profile,
                alive=False,
                ticks_alive=agent_data["ticks_alive"],
                color=agent_data.get("color", "white"),
            )

            # Restore needs
            agent.needs.hunger = agent_data["needs"]["hunger"]
            agent.needs.thirst = agent_data["needs"]["thirst"]
            agent.needs.energy = agent_data["needs"]["energy"]
            agent.needs.health = agent_data["needs"]["health"]
            agent.needs.temperature = agent_data["needs"]["temperature"]

            # Restore inventory
            agent.inventory = agent_data["inventory"].copy()

            # Add to dead registry
            engine.registry._dead[agent_id] = agent

        # Restore death causes
        for agent_id_str, cause in agents_data["death_causes"].items():
            # Find the AgentID in dead agents
            found_agent_id: AgentID | None = None
            for aid in engine.registry._dead:
                if str(aid) == agent_id_str:
                    found_agent_id = aid
                    break
            if found_agent_id:
                engine.registry._death_causes[found_agent_id] = cause

    def _serialize_episodic_memory(self, episodic: EpisodicMemory) -> dict:
        """Serialize episodic memory."""
        episodes = []
        for episode in episodic._episodes:
            episodes.append(
                {
                    "tick": episode.tick,
                    "action_type": episode.action_type,
                    "target": episode.target,
                    "success": episode.success,
                    "needs_delta": episode.needs_delta,
                    "location": list(episode.location),
                    "involved_agent": str(episode.involved_agent)
                    if episode.involved_agent
                    else None,
                }
            )

        interactions = []
        for interaction in episodic._interaction_log:
            interactions.append(
                {
                    "other_agent_id": str(interaction.other_agent_id),
                    "tick": interaction.tick,
                    "was_positive": interaction.was_positive,
                    "interaction_type": interaction.interaction_type,
                }
            )

        return {
            "episodes": episodes,
            "interactions": interactions,
        }

    def _serialize_social_memory(self, social: SocialMemory) -> dict:
        """Serialize social memory."""
        relationships = {}
        for agent_id, rel in social._relationships.items():
            relationships[str(agent_id)] = {
                "trust": rel.trust,
                "interaction_count": rel.interaction_count,
                "last_interaction_tick": rel.last_interaction_tick,
                "net_resources_given": rel.net_resources_given,
                "was_attacked_by": rel.was_attacked_by,
                "was_helped_by": rel.was_helped_by,
            }
        return {"relationships": relationships}

    def _deserialize_memories(self, engine: SimulationEngine, memories_data: dict) -> None:
        """Rebuild memory systems from serialized data."""
        from cogniarch.memory.episodic import Episode, EpisodicMemory, InteractionOutcome
        from cogniarch.memory.social import Relationship, SocialMemory

        for agent_id_str, memory_data in memories_data.items():
            # Find the agent
            agent_id: AgentID | None = None
            for aid in list(engine.registry._agents.keys()) + list(engine.registry._dead.keys()):
                if str(aid) == agent_id_str:
                    agent_id = aid
                    break

            if agent_id is None:
                continue

            # Rebuild episodic memory
            episodic = EpisodicMemory()
            episodic_data: dict[str, Any] = {}
            if isinstance(memory_data, dict):
                episodic_data = memory_data.get("episodic", {})
            for ep_data in episodic_data.get("episodes", []):
                # Find involved agent if present
                involved_agent = None
                if ep_data["involved_agent"]:
                    all_aids = list(engine.registry._agents) + list(engine.registry._dead)
                    for aid in all_aids:
                        if str(aid) == ep_data["involved_agent"]:
                            involved_agent = aid
                            break

                episode = Episode(
                    tick=ep_data["tick"],
                    action_type=ep_data["action_type"],
                    target=ep_data["target"],
                    success=ep_data["success"],
                    needs_delta=ep_data["needs_delta"],
                    location=tuple(ep_data["location"]),
                    involved_agent=involved_agent,
                )
                episodic._episodes.append(episode)

            effectiveness_data_val: dict[str, Any] = {}
            if isinstance(memory_data, dict):
                effectiveness_data_val = memory_data.get("episodic", {})
            for int_data in effectiveness_data_val.get("interactions", []):
                # Find other agent
                other_agent_id = None
                all_aids = list(engine.registry._agents) + list(engine.registry._dead)
                for aid in all_aids:
                    if str(aid) == int_data["other_agent_id"]:
                        other_agent_id = aid
                        break

                if other_agent_id:
                    interaction = InteractionOutcome(
                        other_agent_id=other_agent_id,
                        tick=int_data["tick"],
                        was_positive=int_data["was_positive"],
                        interaction_type=int_data["interaction_type"],
                    )
                    episodic._interaction_log.append(interaction)

            # Rebuild social memory
            social = SocialMemory()
            for other_id_str, rel_data in memory_data["social"]["relationships"].items():
                # Find other agent
                other_agent_id = None
                all_aids = list(engine.registry._agents) + list(engine.registry._dead)
                for aid in all_aids:
                    if str(aid) == other_id_str:
                        other_agent_id = aid
                        break

                if other_agent_id:
                    relationship = Relationship(
                        other_agent_id=other_agent_id,
                        trust=rel_data["trust"],
                        interaction_count=rel_data["interaction_count"],
                        last_interaction_tick=rel_data["last_interaction_tick"],
                        net_resources_given=rel_data["net_resources_given"],
                        was_attacked_by=rel_data["was_attacked_by"],
                        was_helped_by=rel_data["was_helped_by"],
                    )
                    social._relationships[other_agent_id] = relationship

            # Register memories
            engine.registry.register_memory(agent_id, episodic, social)

    def _rebuild_awareness_loops(self, engine: SimulationEngine) -> None:
        """Rebuild awareness loops for living agents, restoring thresholds."""
        from cogniarch.awareness.architecture import build_awareness_loop
        from cogniarch.cognition.thresholds import DecisionThresholds

        for agent in engine.registry.living_agents():
            # Use the agent's archetype to determine architecture
            architecture_name = engine.config.default_architecture

            # Restore thresholds if serialized
            thresholds = None
            agent_id_str = str(agent.agent_id)
            if hasattr(self, "_agent_thresholds") and agent_id_str in self._agent_thresholds:
                thresholds = DecisionThresholds()
                thresholds.import_state(self._agent_thresholds[agent_id_str])

            # Build awareness loop with restored thresholds
            loop = build_awareness_loop(agent, architecture_name, thresholds=thresholds)
            engine.registry.register_awareness_loop(agent.agent_id, loop)

    def _serialize_mailbox(self, mailbox: Mailbox) -> dict:
        """Serialize a single mailbox's history."""
        records = []
        for record in mailbox._history:
            msg = record.message
            records.append(
                {
                    "message": {
                        "id": msg.id,
                        "tick": msg.tick,
                        "sender_id": str(msg.sender_id) if msg.sender_id else None,
                        "receiver_id": str(msg.receiver_id) if msg.receiver_id else None,
                        "message_type": msg.message_type.value,
                        "content": msg.content,
                        "payload": msg.payload,
                        "energy_cost": msg.energy_cost,
                    },
                    "was_sender": record.was_sender,
                    "processed": record.processed,
                }
            )
        return {"history": records}

    def _deserialize_mailboxes(self, engine: SimulationEngine, data: dict) -> None:
        """Restore mailbox histories from serialized data."""
        from cogniarch.communication.protocol import Message, MessageRecord, MessageType

        for agent_id_str, mailbox_data in data.items():
            # Find the matching AgentID
            agent_id = None
            for aid in list(engine.registry._agents.keys()) + list(engine.registry._dead.keys()):
                if str(aid) == agent_id_str:
                    agent_id = aid
                    break

            if agent_id is None:
                continue

            # Get or create the mailbox
            mailbox = engine.message_bus.get_or_create_mailbox(agent_id)

            # Restore history
            for record_data in mailbox_data.get("history", []):
                msg_data = record_data["message"]
                # Reconstruct Message (frozen dataclass)
                message = Message(
                    id=msg_data["id"],
                    tick=msg_data["tick"],
                    sender_id=msg_data["sender_id"],
                    receiver_id=msg_data["receiver_id"],
                    message_type=MessageType(msg_data["message_type"]),
                    content=msg_data["content"],
                    payload=msg_data.get("payload", {}),
                    energy_cost=msg_data.get("energy_cost", 0.5),
                )
                record = MessageRecord(
                    message=message,
                    was_sender=record_data["was_sender"],
                    processed=record_data.get("processed", False),
                )
                mailbox._history.append(record)

    def _restore_srie_caches(self, engine: SimulationEngine, data: dict) -> None:
        """Restore SRIE cached state for awareness loops."""
        for agent_id_str, cache_data in data.items():
            # Find the agent
            for agent in engine.registry.living_agents():
                if str(agent.agent_id) == agent_id_str:
                    loop = engine.registry.get_awareness_loop(agent.agent_id)
                    if loop:
                        loop.srie_cache_from_dict(cache_data)
                    break

    def _restore_cognitive_states(
        self, engine: SimulationEngine, cog_data: dict[str, Any]
    ) -> None:
        """Restore cognitive states from checkpoint data."""
        from cogniarch.cognition.affect import AffectiveState
        from cogniarch.cognition.beliefs import BeliefState
        from cogniarch.cognition.norms import NormState

        STATE_FACTORIES: dict[str, type] = {
            "bayesian": BeliefState,
            "affective": AffectiveState,
            "normative": NormState,
        }

        for agent_id_str, agent_states in cog_data.items():
            # Find matching agent
            for agent in engine.registry.living_agents():
                if str(agent.agent_id) == agent_id_str:
                    for state_type, state_data in agent_states.items():
                        factory = STATE_FACTORIES.get(state_type)
                        if factory:
                            state = factory()
                            state.import_state(state_data)
                            engine.registry.register_cognitive_state(
                                agent.agent_id, state_type, state
                            )
                    break
