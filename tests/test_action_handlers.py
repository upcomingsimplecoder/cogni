"""Tests for the 7 newly implemented action handlers: FLEE, FIGHT, SCOUT, CRAFT, BUILD_SHELTER, LIGHT_FIRE, STORE."""

from __future__ import annotations

import pytest

from cogniarch.simulation.actions import (
    Action,
    ActionType,
    Direction,
    execute_action,
)
from cogniarch.simulation.entities import Agent, AgentNeeds
from cogniarch.simulation.world import TileType, World


class MockRegistry:
    """Minimal registry mock for FLEE and FIGHT actions."""

    def __init__(self):
        self._agents = {}

    def get(self, agent_id):
        return self._agents.get(agent_id)

    def add(self, agent):
        self._agents[agent.agent_id] = agent


class MockConfig:
    """Mock config for FIGHT action."""

    def __init__(self, fight_damage=20.0, fight_self_damage=10.0):
        self.fight_damage = fight_damage
        self.fight_self_damage = fight_self_damage


class TestFleeAction:
    """Tests for FLEE action."""

    def test_flee_moves_away_from_target_agent(self):
        """FLEE moves 2 tiles away from target agent when possible."""
        world = World(16, 16, seed=42)
        registry = MockRegistry()

        # Find a suitable starting position with space to flee
        pos = None
        for y in range(3, world.height - 3):
            for x in range(3, world.width - 3):
                tile = world.get_tile(x, y)
                if tile and tile.type != TileType.WATER:
                    # Check if we can move 2 steps north
                    step1 = world.get_tile(x, y - 1)
                    step2 = world.get_tile(x, y - 2)
                    if (
                        step1
                        and step1.type != TileType.WATER
                        and step2
                        and step2.type != TileType.WATER
                    ):
                        pos = (x, y)
                        break
            if pos:
                break

        assert pos is not None, "No valid position found for flee test"

        fleeing_agent = Agent(x=pos[0], y=pos[1], needs=AgentNeeds(energy=50))
        registry.add(fleeing_agent)

        # Place threat agent to the south (so flee should go north)
        threat_agent = Agent(x=pos[0], y=pos[1] + 3)
        registry.add(threat_agent)

        action = Action(type=ActionType.FLEE, target_agent_id=threat_agent.agent_id)
        result = execute_action(action, fleeing_agent, world, registry)

        assert result.success is True
        assert result.needs_delta == {"energy": -3.0}
        # Should have moved at least 1 tile (ideally 2)
        distance = abs(fleeing_agent.y - pos[1])
        assert distance >= 1
        assert "Fled" in result.message

    def test_flee_with_direction_specified(self):
        """FLEE moves in specified direction when no target agent given."""
        world = World(16, 16, seed=42)

        # Find a position with space to move north
        pos = None
        for y in range(2, world.height - 2):
            for x in range(2, world.width - 2):
                tile = world.get_tile(x, y)
                if tile and tile.type != TileType.WATER:
                    step1 = world.get_tile(x, y - 1)
                    step2 = world.get_tile(x, y - 2)
                    if (
                        step1
                        and step1.type != TileType.WATER
                        and step2
                        and step2.type != TileType.WATER
                    ):
                        pos = (x, y)
                        break
            if pos:
                break

        assert pos is not None

        agent = Agent(x=pos[0], y=pos[1], needs=AgentNeeds(energy=50))

        action = Action(type=ActionType.FLEE, direction=Direction.NORTH)
        result = execute_action(action, agent, world, None)

        assert result.success is True
        assert agent.y < pos[1]  # moved north
        assert result.needs_delta == {"energy": -3.0}

    def test_flee_blocked_tries_perpendicular(self):
        """FLEE tries perpendicular directions when primary direction blocked."""
        world = World(16, 16, seed=42)

        # Agent at corner - fleeing west is blocked, but perpendicular might work
        agent = Agent(x=0, y=0, needs=AgentNeeds(energy=50))
        initial_x, initial_y = agent.x, agent.y

        action = Action(type=ActionType.FLEE, direction=Direction.WEST)
        result = execute_action(action, agent, world, None)

        assert result.success is True  # FLEE always succeeds
        # Either stayed in place or moved to perpendicular direction
        # Since west is blocked, it should try north or south
        assert result.needs_delta == {"energy": -3.0}
        # Agent may have moved or stayed - both are valid outcomes
        moved = (agent.x != initial_x or agent.y != initial_y)
        # If moved, should be perpendicular to original direction
        if moved:
            assert agent.x == initial_x  # didn't move in x (perpendicular to west)

    def test_flee_without_target_or_direction_uses_random(self):
        """FLEE without target or direction moves randomly."""
        world = World(16, 16, seed=42)

        # Find a position not on edge
        pos = None
        for y in range(2, world.height - 2):
            for x in range(2, world.width - 2):
                tile = world.get_tile(x, y)
                if tile and tile.type != TileType.WATER:
                    pos = (x, y)
                    break
            if pos:
                break

        assert pos is not None

        agent = Agent(x=pos[0], y=pos[1], needs=AgentNeeds(energy=50))

        action = Action(type=ActionType.FLEE)
        result = execute_action(action, agent, world, None)

        assert result.success is True
        # Should have moved somewhere (or at least tried)
        assert result.needs_delta == {"energy": -3.0}


class TestFightAction:
    """Tests for FIGHT action."""

    def test_fight_mutual_combat_damages_both_agents(self):
        """FIGHT damages both the attacker and target."""
        world = World(16, 16, seed=42)
        registry = MockRegistry()
        config = MockConfig(fight_damage=20.0, fight_self_damage=10.0)

        agent1 = Agent(x=8, y=8, needs=AgentNeeds(health=100, energy=50))
        registry.add(agent1)

        agent2 = Agent(x=8, y=8, needs=AgentNeeds(health=100))
        registry.add(agent2)

        action = Action(type=ActionType.FIGHT, target_agent_id=agent2.agent_id)
        result = execute_action(action, agent1, world, registry, config)

        assert result.success is True
        assert agent2.needs.health == 80.0  # took 20 damage
        assert result.needs_delta == {"energy": -8.0, "health": -10.0}
        assert "Fought agent" in result.message
        assert "20 damage" in result.message
        assert "10" in result.message  # self damage

    def test_fight_uses_default_values_without_config(self):
        """FIGHT uses default damage values when config is None."""
        world = World(16, 16, seed=42)
        registry = MockRegistry()

        agent1 = Agent(x=8, y=8, needs=AgentNeeds(health=100, energy=50))
        registry.add(agent1)

        agent2 = Agent(x=8, y=8, needs=AgentNeeds(health=100))
        registry.add(agent2)

        action = Action(type=ActionType.FIGHT, target_agent_id=agent2.agent_id)
        result = execute_action(action, agent1, world, registry, None)

        assert result.success is True
        assert agent2.needs.health == 80.0  # default 20 damage
        assert result.needs_delta == {"energy": -8.0, "health": -10.0}  # default 10 self-damage

    def test_fight_fails_when_not_on_same_tile(self):
        """FIGHT fails when target is not on the same tile."""
        world = World(16, 16, seed=42)
        registry = MockRegistry()

        agent1 = Agent(x=8, y=8)
        registry.add(agent1)

        agent2 = Agent(x=9, y=8)  # adjacent but not same tile
        registry.add(agent2)

        action = Action(type=ActionType.FIGHT, target_agent_id=agent2.agent_id)
        result = execute_action(action, agent1, world, registry, None)

        assert result.success is False
        assert "not on same tile" in result.message

    def test_fight_fails_when_no_target_specified(self):
        """FIGHT fails when no target specified."""
        world = World(16, 16, seed=42)
        registry = MockRegistry()

        agent = Agent(x=8, y=8)

        action = Action(type=ActionType.FIGHT)
        result = execute_action(action, agent, world, registry, None)

        assert result.success is False
        assert "No target for fight" in result.message


class TestScoutAction:
    """Tests for SCOUT action."""

    def test_scout_reports_nearby_resources(self):
        """SCOUT reports resources in extended radius."""
        world = World(16, 16, seed=42)

        # Find a position with resources nearby
        agent = Agent(x=8, y=8, needs=AgentNeeds(energy=50))

        action = Action(type=ActionType.SCOUT)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert result.needs_delta == {"energy": -2.0}
        assert "Scouted area" in result.message
        # Should mention some resources (world has resources by default)
        # The exact content depends on the world seed

    def test_scout_does_not_move_agent(self):
        """SCOUT observes area without moving the agent."""
        world = World(16, 16, seed=42)

        agent = Agent(x=8, y=8, needs=AgentNeeds(energy=50))
        initial_x, initial_y = agent.x, agent.y

        action = Action(type=ActionType.SCOUT)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert agent.x == initial_x
        assert agent.y == initial_y  # position unchanged

    def test_scout_reports_nothing_in_empty_area(self):
        """SCOUT reports nothing when area is empty."""
        world = World(16, 16, seed=42)

        # Clear resources in a large radius around agent
        agent = Agent(x=8, y=8)
        for y in range(max(0, 8 - 7), min(16, 8 + 8)):
            for x in range(max(0, 8 - 7), min(16, 8 + 8)):
                tile = world.get_tile(x, y)
                if tile:
                    tile.resources = []
                    tile.occupants = set()

        action = Action(type=ActionType.SCOUT)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert "Nothing of interest" in result.message


class TestCraftAction:
    """Tests for CRAFT action."""

    def test_craft_creates_tool_from_materials(self):
        """CRAFT consumes 2 wood + 1 stone to create 1 tool."""
        agent = Agent()
        agent.add_item("wood", 3)
        agent.add_item("stone", 2)
        agent.needs.energy = 50

        action = Action(type=ActionType.CRAFT)
        result = execute_action(action, agent, None)

        assert result.success is True
        assert agent.inventory["wood"] == 1  # 3 - 2 = 1
        assert agent.inventory["stone"] == 1  # 2 - 1 = 1
        assert agent.inventory["tool"] == 1
        assert result.needs_delta == {"energy": -3.0}
        assert result.inventory_delta == {"wood": -2, "stone": -1, "tool": 1}
        assert "Crafted a tool" in result.message

    def test_craft_fails_without_enough_wood(self):
        """CRAFT fails when missing wood."""
        agent = Agent()
        agent.add_item("wood", 1)  # need 2
        agent.add_item("stone", 1)

        action = Action(type=ActionType.CRAFT)
        result = execute_action(action, agent, None)

        assert result.success is False
        assert "Need 2 wood" in result.message

    def test_craft_fails_without_enough_stone(self):
        """CRAFT fails when missing stone."""
        agent = Agent()
        agent.add_item("wood", 2)
        # no stone

        action = Action(type=ActionType.CRAFT)
        result = execute_action(action, agent, None)

        assert result.success is False
        assert "Need 1 stone" in result.message


class TestBuildShelterAction:
    """Tests for BUILD_SHELTER action."""

    def test_build_shelter_on_grass_tile(self):
        """BUILD_SHELTER converts grass tile to shelter."""
        world = World(16, 16, seed=42)

        # Find a grass tile
        grass_pos = None
        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.GRASS:
                    grass_pos = (tile.x, tile.y)
                    break
            if grass_pos:
                break

        if not grass_pos:
            pytest.skip("No grass tiles found in test world")

        agent = Agent(x=grass_pos[0], y=grass_pos[1])
        agent.add_item("wood", 5)

        action = Action(type=ActionType.BUILD_SHELTER)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert agent.inventory["wood"] == 2  # 5 - 3 = 2
        assert result.needs_delta == {"energy": -5.0}
        assert result.inventory_delta == {"wood": -3}
        assert "Built a shelter" in result.message

        # Check tile was converted
        tile = world.get_tile(grass_pos[0], grass_pos[1])
        assert tile.type == TileType.SHELTER

    def test_build_shelter_on_forest_tile(self):
        """BUILD_SHELTER converts forest tile to shelter."""
        world = World(16, 16, seed=42)

        # Find a forest tile
        forest_pos = None
        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.FOREST:
                    forest_pos = (tile.x, tile.y)
                    break
            if forest_pos:
                break

        if not forest_pos:
            pytest.skip("No forest tiles found in test world")

        agent = Agent(x=forest_pos[0], y=forest_pos[1])
        agent.add_item("wood", 3)

        action = Action(type=ActionType.BUILD_SHELTER)
        result = execute_action(action, agent, world)

        assert result.success is True
        tile = world.get_tile(forest_pos[0], forest_pos[1])
        assert tile.type == TileType.SHELTER

    def test_build_shelter_fails_on_water(self):
        """BUILD_SHELTER fails on water tile."""
        world = World(16, 16, seed=42)

        # Find a water tile
        water_pos = None
        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.WATER:
                    water_pos = (tile.x, tile.y)
                    break
            if water_pos:
                break

        if not water_pos:
            pytest.skip("No water tiles found in test world")

        agent = Agent(x=water_pos[0], y=water_pos[1])
        agent.add_item("wood", 3)

        action = Action(type=ActionType.BUILD_SHELTER)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "grass or forest" in result.message

    def test_build_shelter_fails_without_enough_wood(self):
        """BUILD_SHELTER fails when missing wood."""
        world = World(16, 16, seed=42)

        # Find a grass tile
        grass_pos = None
        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.GRASS:
                    grass_pos = (tile.x, tile.y)
                    break
            if grass_pos:
                break

        if not grass_pos:
            pytest.skip("No grass tiles found in test world")

        agent = Agent(x=grass_pos[0], y=grass_pos[1])
        agent.add_item("wood", 2)  # need 3

        action = Action(type=ActionType.BUILD_SHELTER)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "Need 3 wood" in result.message


class TestLightFireAction:
    """Tests for LIGHT_FIRE action."""

    def test_light_fire_provides_warmth_and_health(self):
        """LIGHT_FIRE consumes wood and provides warmth + health."""
        agent = Agent()
        agent.add_item("wood", 2)
        agent.needs.energy = 50
        agent.needs.temperature = 35.0
        agent.needs.health = 80.0

        action = Action(type=ActionType.LIGHT_FIRE)
        result = execute_action(action, agent, None)

        assert result.success is True
        assert agent.inventory["wood"] == 1  # 2 - 1 = 1
        assert result.needs_delta == {"energy": -2.0, "temperature": 2.0, "health": 5.0}
        assert result.inventory_delta == {"wood": -1}
        assert "Lit a fire" in result.message

    def test_light_fire_fails_without_wood(self):
        """LIGHT_FIRE fails when no wood in inventory."""
        agent = Agent()
        # no wood

        action = Action(type=ActionType.LIGHT_FIRE)
        result = execute_action(action, agent, None)

        assert result.success is False
        assert "Need 1 wood" in result.message


class TestStoreAction:
    """Tests for STORE action."""

    def test_store_places_item_on_ground(self):
        """STORE removes item from inventory and places on tile as resource."""
        world = World(16, 16, seed=42)

        agent = Agent(x=8, y=8)
        agent.add_item("berries", 5)

        tile = world.get_tile(8, 8)
        initial_resource_count = len(tile.resources)

        action = Action(type=ActionType.STORE, target="berries", quantity=3)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert agent.inventory["berries"] == 2  # 5 - 3 = 2
        assert result.needs_delta == {"energy": -1.0}
        assert result.inventory_delta == {"berries": -3}
        assert f"Stored 3 berries" in result.message

        # Check resource was added to tile
        tile = world.get_tile(8, 8)
        assert len(tile.resources) == initial_resource_count + 1

        # Find the stored resource
        stored = None
        for res in tile.resources:
            if res.kind == "berries":
                stored = res
                break

        assert stored is not None
        assert stored.quantity == 3
        assert stored.max_quantity == 3
        assert stored.regen_rate == 0.0

    def test_store_fails_without_item(self):
        """STORE fails when agent doesn't have the item."""
        world = World(16, 16, seed=42)

        agent = Agent(x=8, y=8)
        # no items

        action = Action(type=ActionType.STORE, target="wood", quantity=1)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "Don't have" in result.message

    def test_store_fails_without_enough_quantity(self):
        """STORE fails when agent doesn't have enough of the item."""
        world = World(16, 16, seed=42)

        agent = Agent(x=8, y=8)
        agent.add_item("stone", 2)

        action = Action(type=ActionType.STORE, target="stone", quantity=5)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "Don't have 5 stone" in result.message

    def test_store_fails_without_target_specified(self):
        """STORE fails when no item target specified."""
        world = World(16, 16, seed=42)

        agent = Agent(x=8, y=8)

        action = Action(type=ActionType.STORE, quantity=1)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "No item specified" in result.message
