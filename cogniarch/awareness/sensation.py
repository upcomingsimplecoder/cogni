"""Sensation module: assembles perception from world state for an agent."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from cogniarch.awareness.types import (
    AgentSummary,
    ClusterContext,
    EmergentContext,
    NetworkContext,
    Sensation,
    SpecializationContext,
    TerritoryContext,
    TileSummary,
)
from cogniarch.emergence.events import EmergentEvent

if TYPE_CHECKING:
    from cogniarch.simulation.engine import SimulationEngine
    from cogniarch.simulation.entities import Agent


class SensationModule:
    """Assembles a Sensation object from world state for a specific agent.

    This is the agent's 'eyes and ears' — what it can perceive each tick.
    """

    def perceive(self, agent: Agent, engine: SimulationEngine) -> Sensation:
        """Build a Sensation snapshot for this agent.

        Perceives:
        - Own needs, position, inventory, traits
        - Visible tiles (within vision_radius) with resource info
        - Visible agents (on visible tiles) with rough health assessment
        - Incoming messages (drained from mailbox)
        - Time of day
        """
        visible_tiles = self._scan_tiles(agent, engine)
        visible_agents = self._scan_agents(agent, engine, visible_tiles)
        messages = self._drain_messages(agent, engine)

        return Sensation(
            tick=engine.state.tick,
            own_needs={
                "hunger": agent.needs.hunger,
                "thirst": agent.needs.thirst,
                "energy": agent.needs.energy,
                "health": agent.needs.health,
            },
            own_position=(agent.x, agent.y),
            own_inventory=dict(agent.inventory),
            visible_tiles=visible_tiles,
            visible_agents=visible_agents,
            incoming_messages=messages,
            time_of_day=engine.state.time_of_day,
            own_traits=agent.profile.traits.as_dict()
            if agent.profile and agent.profile.traits
            else {},
            emergent_context=self._scan_emergence(
                agent, engine, vision_radius=engine.config.vision_radius
            ),
        )

    def _scan_emergence(
        self, agent: Agent, engine: SimulationEngine, *, vision_radius: int = 5
    ) -> EmergentContext:
        """Scan recent emergence events and build EmergentContext."""
        if not getattr(engine.config, "emergence_awareness_enabled", True):
            return EmergentContext()

        lookback = getattr(engine.config, "emergence_lookback_ticks", 10)
        current_tick = engine.state.tick
        min_tick = current_tick - lookback
        agent_id = agent.agent_id
        ax, ay = agent.x, agent.y
        max_dist = vision_radius * 2  # Can sense emergence patterns wider than individual tiles

        # Collect recent emergence events from history
        events: list[EmergentEvent] = []
        for record in engine.state.history:
            if record.tick < min_tick:
                continue
            if hasattr(record, "emergent_events") and record.emergent_events:
                events.extend(record.emergent_events)

        clusters: list[ClusterContext] = []
        territories: list[TerritoryContext] = []
        networks: list[NetworkContext] = []
        specializations: list[SpecializationContext] = []

        am_in_cluster = False
        am_in_foreign_territory = False
        am_territorial = False
        am_in_sharing_network = False

        for event in events:
            if event.pattern_type == "cluster":
                center = event.data.get("center", (0.0, 0.0))
                dist = math.sqrt((ax - center[0]) ** 2 + (ay - center[1]) ** 2)
                # Include if agent is involved OR cluster is within sensing range
                if agent_id in event.agents_involved or dist <= max_dist:
                    cluster = ClusterContext(
                        center=center,
                        agent_ids=list(event.agents_involved),
                        duration=event.data.get("duration", 0),
                        distance_to_me=dist,
                    )
                    clusters.append(cluster)
                    if agent_id in event.agents_involved:
                        am_in_cluster = True

            elif event.pattern_type == "territory":
                center = event.data.get("center", (0.0, 0.0))
                radius = event.data.get("radius", 0.0)
                dist = math.sqrt((ax - center[0]) ** 2 + (ay - center[1]) ** 2)
                is_mine = agent_id in event.agents_involved
                am_inside = dist <= radius

                if is_mine or dist <= max_dist:
                    territory = TerritoryContext(
                        owner_id=event.agents_involved[0] if event.agents_involved else None,
                        center=center,
                        radius=radius,
                        is_mine=is_mine,
                        am_inside=am_inside,
                        threat_count=event.data.get("threats", 0),
                    )
                    territories.append(territory)
                    if is_mine:
                        am_territorial = True
                    elif am_inside:
                        am_in_foreign_territory = True

            elif event.pattern_type == "sharing_network":
                if agent_id in event.agents_involved:
                    partners = [a for a in event.agents_involved if a != agent_id]
                    network = NetworkContext(
                        partner_ids=partners,
                        exchange_count=event.data.get("exchange_count", 0),
                        am_member=True,
                    )
                    networks.append(network)
                    am_in_sharing_network = True

            elif event.pattern_type == "specialization":
                spec_agent = event.agents_involved[0] if event.agents_involved else None
                specializations.append(
                    SpecializationContext(
                        agent_id=spec_agent,
                        category=event.data.get("category", "unknown"),
                        ratio=event.data.get("ratio", 0.0),
                        is_me=(spec_agent == agent_id),
                    )
                )

        # --- Enrich from episodic memory ---
        if getattr(engine.config, "emergence_memory_enabled", False):
            mem = engine.registry.get_memory(agent_id)
            if mem:
                episodic_mem, _ = mem
                if hasattr(episodic_mem, "emergence_near"):
                    remembered = episodic_mem.emergence_near(
                        (float(ax), float(ay)), radius=float(max_dist)
                    )
                    for obs in remembered:
                        # Skip if we already have this pattern from current events
                        # (simple dedup: same type + close location)
                        already_seen = False
                        if obs.pattern_type == "cluster":
                            for c in clusters:
                                if (abs(c.center[0] - obs.location[0]) < 1.0
                                        and abs(c.center[1] - obs.location[1]) < 1.0):
                                    already_seen = True
                                    break
                            if not already_seen:
                                dist = math.sqrt(
                                    (ax - obs.location[0]) ** 2
                                    + (ay - obs.location[1]) ** 2
                                )
                                clusters.append(ClusterContext(
                                    center=obs.location,
                                    agent_ids=list(obs.agents_involved),
                                    duration=0,  # unknown from memory
                                    distance_to_me=dist,
                                ))
                                if obs.my_role == "member":
                                    am_in_cluster = True

                        elif obs.pattern_type == "territory":
                            for t in territories:
                                if (abs(t.center[0] - obs.location[0]) < 1.0
                                        and abs(t.center[1] - obs.location[1]) < 1.0):
                                    already_seen = True
                                    break
                            if not already_seen:
                                dist = math.sqrt(
                                    (ax - obs.location[0]) ** 2
                                    + (ay - obs.location[1]) ** 2
                                )
                                # Default radius for remembered territory
                                raw_radius = getattr(
                                    engine.config, "territory_radius", None
                                )
                                default_radius = (
                                    float(raw_radius)
                                    if isinstance(raw_radius, (int, float))
                                    else 5.0
                                )
                                is_mine = obs.my_role == "member"
                                am_inside = dist <= default_radius
                                owner = (
                                    obs.agents_involved[0]
                                    if obs.agents_involved
                                    else None
                                )
                                territories.append(TerritoryContext(
                                    owner_id=owner,
                                    center=obs.location,
                                    radius=float(default_radius),
                                    is_mine=is_mine,
                                    am_inside=am_inside,
                                    threat_count=0,
                                ))
                                if is_mine:
                                    am_territorial = True
                                elif am_inside:
                                    am_in_foreign_territory = True

                        elif obs.pattern_type == "sharing_network":
                            if obs.my_role == "member":
                                partners = [
                                    a for a in obs.agents_involved
                                    if a != agent_id
                                ]
                                # Check dedup
                                for n in networks:
                                    if set(n.partner_ids) == set(partners):
                                        already_seen = True
                                        break
                                if not already_seen:
                                    networks.append(NetworkContext(
                                        partner_ids=partners,
                                        exchange_count=0,
                                        am_member=True,
                                    ))
                                    am_in_sharing_network = True

        # Summary scores
        social_density = min(1.0, len(clusters) * 0.3 + (0.2 if am_in_cluster else 0.0))
        territorial_pressure = min(
            1.0,
            sum(t.threat_count * 0.2 for t in territories if not t.is_mine and t.am_inside),
        )
        cooperation_signal = min(1.0, sum(n.exchange_count * 0.1 for n in networks))

        return EmergentContext(
            nearby_clusters=clusters,
            active_territories=territories,
            sharing_networks=networks,
            nearby_specializations=specializations,
            am_in_cluster=am_in_cluster,
            am_in_foreign_territory=am_in_foreign_territory,
            am_territorial=am_territorial,
            am_in_sharing_network=am_in_sharing_network,
            social_density=social_density,
            territorial_pressure=territorial_pressure,
            cooperation_signal=cooperation_signal,
        )

    def _scan_tiles(self, agent: Agent, engine: SimulationEngine) -> list[TileSummary]:
        """Get visible tile summaries within vision radius."""
        raw_tiles = engine.world.get_tiles_in_radius(agent.x, agent.y, engine.config.vision_radius)
        summaries = []
        for t in raw_tiles:
            summaries.append(
                TileSummary(
                    x=t.x,
                    y=t.y,
                    tile_type=t.type.value,
                    resources=[(r.kind, r.quantity) for r in t.resources if r.quantity > 0],
                    occupants=[oid for oid in t.occupants if oid != agent.agent_id],
                )
            )
        return summaries

    def _scan_agents(
        self, agent: Agent, engine: SimulationEngine, tiles: list[TileSummary]
    ) -> list[AgentSummary]:
        """Identify visible agents and assess them."""
        visible = []
        seen_ids: set = set()

        for tile in tiles:
            for occ_id in tile.occupants:
                if occ_id in seen_ids:
                    continue
                seen_ids.add(occ_id)

                # Look up the agent from registry
                other = None
                if hasattr(engine, "registry"):
                    other = engine.registry.get(occ_id)

                if other is not None:
                    # Look up last action from engine's history buffer
                    last_action_data = engine._last_tick_actions.get(occ_id, ("", False, None))
                    action_type, success, target_id = last_action_data

                    visible.append(
                        AgentSummary(
                            agent_id=occ_id,
                            position=(other.x, other.y),
                            apparent_health=self._assess_health(other),
                            is_carrying_items=bool(other.inventory),
                            last_action=action_type if success else "",
                            last_action_target=target_id if success else None,
                        )
                    )

        return visible

    def _assess_health(self, agent: Agent) -> str:
        """Rough visual assessment of another agent's condition."""
        avg = (
            agent.needs.hunger + agent.needs.thirst + agent.needs.energy + agent.needs.health
        ) / 4
        if avg > 60:
            return "healthy"
        elif avg > 30:
            return "injured"
        return "critical"

    def _drain_messages(self, agent: Agent, engine: SimulationEngine) -> list:
        """Get incoming messages for this agent from the message bus."""
        if hasattr(engine, "message_bus"):
            mailbox = engine.message_bus.get_or_create_mailbox(agent.agent_id)
            result: list = mailbox.drain_inbox()
            return result
        return []
