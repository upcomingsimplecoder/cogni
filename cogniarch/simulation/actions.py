"""Action definitions and execution for the survival simulation.

This module defines all available actions an agent can take, along with the
logic to execute them and compute their effects on the agent and world.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cogniarch.simulation.entities import Agent
    from cogniarch.simulation.world import World


class ActionType(enum.Enum):
    """All possible action types in the simulation."""

    MOVE = "move"
    GATHER = "gather"
    EAT = "eat"
    DRINK = "drink"
    REST = "rest"
    BUILD_SHELTER = "build_shelter"
    CRAFT = "craft"
    LIGHT_FIRE = "light_fire"
    FLEE = "flee"
    FIGHT = "fight"
    SCOUT = "scout"
    WAIT = "wait"
    STORE = "store"
    GIVE = "give"
    SEND_MESSAGE = "send_message"
    ATTACK = "attack"


class Direction(enum.Enum):
    """Cardinal directions for movement."""

    NORTH = (0, -1)
    SOUTH = (0, 1)
    EAST = (1, 0)
    WEST = (-1, 0)


@dataclass
class Action:
    """An action to be executed by an agent."""

    type: ActionType
    target: str | None = None  # resource kind, item name, etc.
    direction: Direction | None = None  # for MOVE/FLEE
    target_agent_id: object | None = None
    quantity: int = 1


@dataclass
class ActionResult:
    """The result of executing an action."""

    action: Action
    success: bool
    message: str
    needs_delta: dict[str, float] | None = None  # changes to needs
    inventory_delta: dict[str, int] | None = None  # changes to inventory


def execute_action(
    action: Action, agent: Agent, world: World, registry: object | None = None,
    config: object | None = None,
) -> ActionResult:
    """Execute an action and return the result."""
    match action.type:
        case ActionType.MOVE:
            return _execute_move(action, agent, world)
        case ActionType.GATHER:
            return _execute_gather(action, agent, world)
        case ActionType.EAT:
            return _execute_eat(action, agent)
        case ActionType.DRINK:
            return _execute_drink(action, agent)
        case ActionType.REST:
            return _execute_rest(action, agent)
        case ActionType.WAIT:
            return ActionResult(action=action, success=True, message="Waited.")
        case ActionType.GIVE:
            return _execute_give(action, agent, world, registry)
        case ActionType.ATTACK:
            return _execute_attack(action, agent, world, registry, config)
        case ActionType.SEND_MESSAGE:
            return _execute_send_message(action, agent, config)
        case ActionType.FLEE:
            return _execute_flee(action, agent, world, registry)
        case ActionType.FIGHT:
            return _execute_fight(action, agent, world, registry, config)
        case ActionType.SCOUT:
            return _execute_scout(action, agent, world)
        case ActionType.CRAFT:
            return _execute_craft(action, agent)
        case ActionType.BUILD_SHELTER:
            return _execute_build_shelter(action, agent, world)
        case ActionType.LIGHT_FIRE:
            return _execute_light_fire(action, agent)
        case ActionType.STORE:
            return _execute_store(action, agent, world)
        case _:
            # Fallback: check plugin registry for custom action handlers
            from cogniarch.plugins.registry import PluginRegistry

            handler = PluginRegistry.get_action_handler(action.type.value)
            if handler is not None:
                return handler(action, agent, world, registry=registry, config=config)
            return ActionResult(
                action=action,
                success=False,
                message=f"Action {action.type.value} not yet implemented.",
            )


def _execute_move(action: Action, agent: Agent, world: World) -> ActionResult:
    """Execute a MOVE action."""
    if action.direction is None:
        return ActionResult(action=action, success=False, message="No direction specified.")
    dx, dy = action.direction.value
    new_x, new_y = agent.x + dx, agent.y + dy
    tile = world.get_tile(new_x, new_y)
    if tile is None:
        return ActionResult(action=action, success=False, message="Cannot move out of bounds.")
    # Water tiles block movement (can't walk on water)
    from cogniarch.simulation.world import TileType

    if tile.type == TileType.WATER:
        return ActionResult(action=action, success=False, message="Cannot walk on water.")
    agent.x, agent.y = new_x, new_y
    # Moving costs energy
    return ActionResult(
        action=action,
        success=True,
        message=f"Moved {action.direction.name.lower()} to ({new_x}, {new_y}).",
        needs_delta={"energy": -1.0},
    )


def _execute_gather(action: Action, agent: Agent, world: World) -> ActionResult:
    """Execute a GATHER action.

    Checks the agent's tile first, then adjacent tiles. This allows
    gathering water from adjacent water tiles (agents can't stand on water).
    """
    target_kind = action.target

    # Check agent's own tile first
    tile = world.get_tile(agent.x, agent.y)
    if tile is not None:
        result = _try_harvest_from_tile(action, agent, tile, target_kind)
        if result is not None:
            return result

    # Check adjacent tiles (allows gathering water from shoreline)
    for dx, dy in [(0, -1), (0, 1), (1, 0), (-1, 0)]:
        adj = world.get_tile(agent.x + dx, agent.y + dy)
        if adj is not None:
            result = _try_harvest_from_tile(action, agent, adj, target_kind)
            if result is not None:
                return result

    return ActionResult(action=action, success=False, message="Nothing to gather here or nearby.")


def _try_harvest_from_tile(
    action: Action, agent: Agent, tile: object, target_kind: str | None
) -> ActionResult | None:
    """Try to harvest a resource from a tile. Returns None if nothing found."""
    if not hasattr(tile, "resources"):
        return None
    for resource in tile.resources:
        if target_kind and resource.kind != target_kind:
            continue
        if resource.quantity > 0:
            taken = resource.harvest(1)
            if taken > 0:
                item_name = _resource_to_item(resource.kind)
                agent.add_item(item_name, taken)
                return ActionResult(
                    action=action,
                    success=True,
                    message=f"Gathered {taken} {item_name}.",
                    inventory_delta={item_name: taken},
                    needs_delta={"energy": -0.5},
                )
    return None


def _resource_to_item(kind: str) -> str:
    """Map resource kinds to inventory item names."""
    mapping = {
        "berry_bush": "berries",
        "wood": "wood",
        "stone": "stone",
        "water_source": "water",
    }
    return mapping.get(kind, kind)


def _execute_eat(action: Action, agent: Agent) -> ActionResult:
    """Execute an EAT action."""
    # Try to eat berries from inventory
    if agent.remove_item("berries", 1):
        return ActionResult(
            action=action,
            success=True,
            message="Ate berries.",
            needs_delta={"hunger": 15.0},
            inventory_delta={"berries": -1},
        )
    return ActionResult(action=action, success=False, message="No food in inventory.")


def _execute_drink(action: Action, agent: Agent) -> ActionResult:
    """Execute a DRINK action."""
    if agent.remove_item("water", 1):
        return ActionResult(
            action=action,
            success=True,
            message="Drank water.",
            needs_delta={"thirst": 20.0},
            inventory_delta={"water": -1},
        )
    return ActionResult(action=action, success=False, message="No water in inventory.")


def _execute_rest(action: Action, agent: Agent) -> ActionResult:
    """Execute a REST action."""
    return ActionResult(
        action=action,
        success=True,
        message="Rested for a tick.",
        needs_delta={"energy": 10.0},
    )


def _execute_give(action: Action, agent: Agent, world: World, registry: object) -> ActionResult:
    """Transfer items to an adjacent or co-located agent."""
    if not action.target_agent_id or registry is None:
        return ActionResult(action=action, success=False, message="No target agent specified.")

    if not hasattr(registry, "get"):
        return ActionResult(action=action, success=False, message="Invalid registry.")

    target_agent = registry.get(action.target_agent_id)  # type: ignore[attr-defined]
    if target_agent is None:
        return ActionResult(action=action, success=False, message="Target agent not found.")

    # Check adjacency (manhattan distance <= 1)
    dist = abs(agent.x - target_agent.x) + abs(agent.y - target_agent.y)
    if dist > 1:
        return ActionResult(action=action, success=False, message="Target agent too far away.")

    item = action.target
    qty = action.quantity
    if item and agent.remove_item(item, qty):
        target_agent.add_item(item, qty)
        return ActionResult(
            action=action,
            success=True,
            message=f"Gave {qty} {item} to agent {action.target_agent_id}.",
            inventory_delta={item: -qty},
        )
    return ActionResult(action=action, success=False, message="Don't have that item to give.")


def _execute_attack(
    action: Action, agent: Agent, world: World, registry: object,
    config: object | None = None,
) -> ActionResult:
    """Attack a co-located agent."""
    if not action.target_agent_id or registry is None:
        return ActionResult(action=action, success=False, message="No target for attack.")

    if not hasattr(registry, "get"):
        return ActionResult(action=action, success=False, message="Invalid registry.")

    target_agent = registry.get(action.target_agent_id)  # type: ignore[attr-defined]
    if target_agent is None:
        return ActionResult(action=action, success=False, message="Target agent not found.")

    # Must be on same tile
    if (agent.x, agent.y) != (target_agent.x, target_agent.y):
        return ActionResult(action=action, success=False, message="Target not on same tile.")

    # Read combat values from config, falling back to defaults
    damage = getattr(config, "attack_damage", 15.0)
    self_damage = getattr(config, "attack_self_damage", 2.0)
    energy_cost = getattr(config, "attack_energy_cost", 5.0)

    # Deal damage to target
    target_agent.needs.health = max(0.0, target_agent.needs.health - damage)

    return ActionResult(
        action=action,
        success=True,
        message=f"Attacked agent {action.target_agent_id}. Dealt {damage:g} damage.",
        needs_delta={"energy": -energy_cost, "health": -self_damage},
    )


def _execute_send_message(
    action: Action, agent: Agent, config: object | None = None
) -> ActionResult:
    """Send a message (energy cost only — actual routing via MessageBus)."""
    energy_cost = getattr(config, "message_energy_cost", 0.5)
    return ActionResult(
        action=action,
        success=True,
        message="Message queued for delivery.",
        needs_delta={"energy": -energy_cost},
    )


def _execute_flee(
    action: Action, agent: Agent, world: World, registry: object | None = None
) -> ActionResult:
    """Execute a FLEE action — sprint 2 tiles away from threat."""
    import random

    from cogniarch.simulation.world import TileType

    target_x, target_y = None, None

    # Try to determine threat location
    if action.target_agent_id and registry is not None and hasattr(registry, "get"):
        target_agent = registry.get(action.target_agent_id)  # type: ignore[attr-defined]
        if target_agent is not None:
            target_x, target_y = target_agent.x, target_agent.y

    # Compute flee direction
    flee_dx, flee_dy = 0, 0
    if target_x is not None and target_y is not None:
        # Flee away from target agent
        dx = agent.x - target_x
        dy = agent.y - target_y
        # Normalize to -1, 0, 1
        flee_dx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        flee_dy = 1 if dy > 0 else (-1 if dy < 0 else 0)
    elif action.direction is not None:
        # Flee in specified direction
        flee_dx, flee_dy = action.direction.value
    else:
        # Random flee direction
        directions = [(0, -1), (0, 1), (1, 0), (-1, 0)]
        flee_dx, flee_dy = random.choice(directions)

    # Try to move 2 steps in flee direction
    steps_taken = 0
    final_x, final_y = agent.x, agent.y

    for step in range(2):
        new_x = final_x + flee_dx
        new_y = final_y + flee_dy
        tile = world.get_tile(new_x, new_y)

        if tile is not None and tile.type != TileType.WATER:
            final_x, final_y = new_x, new_y
            steps_taken += 1
        elif step == 0:
            # First step blocked, try perpendicular directions
            perp_dirs = [(-flee_dy, flee_dx), (flee_dy, -flee_dx)]
            moved = False
            for perp_dx, perp_dy in perp_dirs:
                new_x = final_x + perp_dx
                new_y = final_y + perp_dy
                tile = world.get_tile(new_x, new_y)
                if tile is not None and tile.type != TileType.WATER:
                    final_x, final_y = new_x, new_y
                    flee_dx, flee_dy = perp_dx, perp_dy  # Update direction for step 2
                    steps_taken += 1
                    moved = True
                    break
            if not moved:
                break
        else:
            break

    agent.x, agent.y = final_x, final_y

    if steps_taken > 0:
        message = f"Fled {steps_taken} tile(s) to ({final_x}, {final_y})."
    else:
        message = "Fled but couldn't move (blocked)."

    return ActionResult(
        action=action,
        success=True,
        message=message,
        needs_delta={"energy": -3.0},
    )


def _execute_fight(
    action: Action, agent: Agent, world: World, registry: object,
    config: object | None = None,
) -> ActionResult:
    """Execute a FIGHT action — mutual combat with another agent."""
    if not action.target_agent_id or registry is None:
        return ActionResult(action=action, success=False, message="No target for fight.")

    if not hasattr(registry, "get"):
        return ActionResult(action=action, success=False, message="Invalid registry.")

    target_agent = registry.get(action.target_agent_id)  # type: ignore[attr-defined]
    if target_agent is None:
        return ActionResult(action=action, success=False, message="Target agent not found.")

    # Must be on same tile
    if (agent.x, agent.y) != (target_agent.x, target_agent.y):
        return ActionResult(action=action, success=False, message="Target not on same tile.")

    # Read combat values from config
    damage = getattr(config, "fight_damage", 20.0)
    self_damage = getattr(config, "fight_self_damage", 10.0)

    # Deal damage to both agents
    target_agent.needs.health = max(0.0, target_agent.needs.health - damage)

    msg = f"Fought agent {action.target_agent_id}. Dealt {damage:g} damage, "
    msg += f"took {self_damage:g}."
    return ActionResult(
        action=action,
        success=True,
        message=msg,
        needs_delta={"energy": -8.0, "health": -self_damage},
    )


def _execute_scout(action: Action, agent: Agent, world: World) -> ActionResult:
    """Execute a SCOUT action — observe extended area without moving."""
    tiles = world.get_tiles_in_radius(agent.x, agent.y, 6)

    # Count resources and agents in view
    resource_counts: dict[str, int] = {}
    agent_count = 0

    for tile in tiles:
        for resource in tile.resources:
            if resource.quantity > 0:
                count = resource_counts.get(resource.kind, 0)
                resource_counts[resource.kind] = count + resource.quantity
        agent_count += len(tile.occupants)

    # Build message
    if resource_counts or agent_count > 0:
        resource_msg = ", ".join(f"{count} {kind}" for kind, count in resource_counts.items())
        msg_parts = []
        if resource_msg:
            msg_parts.append(f"Resources: {resource_msg}")
        if agent_count > 1:  # Exclude self
            msg_parts.append(f"{agent_count - 1} other agent(s)")
        message = f"Scouted area. {'; '.join(msg_parts)}."
    else:
        message = "Scouted area. Nothing of interest nearby."

    return ActionResult(
        action=action,
        success=True,
        message=message,
        needs_delta={"energy": -2.0},
    )


def _execute_craft(action: Action, agent: Agent) -> ActionResult:
    """Execute a CRAFT action — combine materials to create a tool."""
    # Check materials
    if not agent.has_item("wood", 2):
        return ActionResult(action=action, success=False, message="Need 2 wood to craft.")
    if not agent.has_item("stone", 1):
        return ActionResult(action=action, success=False, message="Need 1 stone to craft.")

    # Remove materials and add tool
    agent.remove_item("wood", 2)
    agent.remove_item("stone", 1)
    agent.add_item("tool", 1)

    return ActionResult(
        action=action,
        success=True,
        message="Crafted a tool.",
        needs_delta={"energy": -3.0},
        inventory_delta={"wood": -2, "stone": -1, "tool": 1},
    )


def _execute_build_shelter(action: Action, agent: Agent, world: World) -> ActionResult:
    """Execute a BUILD_SHELTER action — construct shelter on current tile."""
    from cogniarch.simulation.world import TileType

    # Check materials
    if not agent.has_item("wood", 3):
        return ActionResult(action=action, success=False, message="Need 3 wood to build shelter.")

    # Check tile type
    tile = world.get_tile(agent.x, agent.y)
    if tile is None:
        return ActionResult(action=action, success=False, message="Invalid location.")

    if tile.type not in (TileType.GRASS, TileType.FOREST):
        return ActionResult(
            action=action,
            success=False,
            message="Can only build shelter on grass or forest tiles.",
        )

    # Remove materials and build
    agent.remove_item("wood", 3)
    tile.type = TileType.SHELTER

    return ActionResult(
        action=action,
        success=True,
        message="Built a shelter.",
        needs_delta={"energy": -5.0},
        inventory_delta={"wood": -3},
    )


def _execute_light_fire(action: Action, agent: Agent) -> ActionResult:
    """Execute a LIGHT_FIRE action — burn wood for warmth and health."""
    # Check materials
    if not agent.has_item("wood", 1):
        return ActionResult(action=action, success=False, message="Need 1 wood to light fire.")

    # Remove wood and provide warmth
    agent.remove_item("wood", 1)

    return ActionResult(
        action=action,
        success=True,
        message="Lit a fire. Feeling warm.",
        needs_delta={"energy": -2.0, "temperature": 2.0, "health": 5.0},
        inventory_delta={"wood": -1},
    )


def _execute_store(action: Action, agent: Agent, world: World) -> ActionResult:
    """Execute a STORE action — place items on current tile as resource."""
    from cogniarch.simulation.world import Resource

    item = action.target
    qty = action.quantity

    if not item:
        return ActionResult(action=action, success=False, message="No item specified to store.")

    # Check if agent has the item
    if not agent.has_item(item, qty):
        return ActionResult(
            action=action,
            success=False,
            message=f"Don't have {qty} {item} to store.",
        )

    # Get current tile
    tile = world.get_tile(agent.x, agent.y)
    if tile is None:
        return ActionResult(action=action, success=False, message="Invalid location.")

    # Remove from inventory and add to tile
    agent.remove_item(item, qty)
    tile.resources.append(Resource(kind=item, quantity=qty, max_quantity=qty, regen_rate=0.0))

    return ActionResult(
        action=action,
        success=True,
        message=f"Stored {qty} {item} on ground.",
        needs_delta={"energy": -1.0},
        inventory_delta={item: -qty},
    )
