"""Tests for World tile grid and mechanics.

Tests tile generation, biome distribution, tile access,
radius queries, agent placement/movement, and resource mechanics.
"""

from cogniarch.simulation.world import TileType, World, Resource


class TestTileGeneration:
    """Test world grid generation."""

    def test_creates_correct_dimensions(self, config):
        """World grid matches configured dimensions."""
        world = World(config.world_width, config.world_height, config.seed)

        assert len(world.tiles) == config.world_height
        assert all(len(row) == config.world_width for row in world.tiles)

    def test_biome_distribution(self):
        """Biomes distributed approximately as specified."""
        world = World(64, 64, seed=42)
        total = 64 * 64
        counts = {
            TileType.GRASS: 0,
            TileType.FOREST: 0,
            TileType.WATER: 0,
            TileType.ROCK: 0,
        }

        for row in world.tiles:
            for tile in row:
                counts[tile.type] += 1

        # Grass ~50%, forest ~25%, water ~15%, rock ~10%
        # Allow generous margins since it's probabilistic
        assert 0.40 < counts[TileType.GRASS] / total < 0.60
        assert 0.15 < counts[TileType.FOREST] / total < 0.35
        assert 0.08 < counts[TileType.WATER] / total < 0.22
        assert 0.05 < counts[TileType.ROCK] / total < 0.20

    def test_tiles_have_coordinates(self, world):
        """Each tile stores its x,y coordinates."""
        for y in range(world.height):
            for x in range(world.width):
                tile = world.tiles[y][x]
                assert tile.x == x
                assert tile.y == y


class TestTileAccess:
    """Test tile access methods."""

    def test_get_tile_valid_coords(self, world):
        """get_tile returns tile for valid coordinates."""
        tile = world.get_tile(5, 5)

        assert tile is not None
        assert tile.x == 5
        assert tile.y == 5

    def test_get_tile_out_of_bounds_returns_none(self, world):
        """get_tile returns None for out-of-bounds coordinates."""
        assert world.get_tile(-1, 0) is None
        assert world.get_tile(0, -1) is None
        assert world.get_tile(world.width, 0) is None
        assert world.get_tile(0, world.height) is None
        assert world.get_tile(999, 999) is None

    def test_get_tiles_in_radius(self, world):
        """get_tiles_in_radius returns tiles within circular radius."""
        tiles = world.get_tiles_in_radius(8, 8, radius=2)

        # Circular radius formula: dx^2 + dy^2 <= r^2
        # For radius 2: should include (8,8), (9,8), (7,8), (8,9), (8,7),
        # (9,9), (7,7), etc. but not (10,10)
        assert len(tiles) > 0
        for tile in tiles:
            dx = tile.x - 8
            dy = tile.y - 8
            assert dx * dx + dy * dy <= 2 * 2

    def test_get_tiles_in_radius_respects_bounds(self, world):
        """get_tiles_in_radius excludes out-of-bounds tiles."""
        # Query radius at edge of world
        tiles = world.get_tiles_in_radius(0, 0, radius=3)

        assert len(tiles) > 0
        for tile in tiles:
            assert 0 <= tile.x < world.width
            assert 0 <= tile.y < world.height


class TestAgentPlacement:
    """Test agent placement and movement."""

    def test_place_agent_updates_occupants(self, world):
        """place_agent adds agent to tile occupants."""
        agent_id = "test_agent"
        world.place_agent(agent_id, (5, 5))

        tile = world.get_tile(5, 5)
        assert agent_id in tile.occupants

    def test_remove_agent_updates_occupants(self, world):
        """remove_agent removes agent from tile occupants."""
        agent_id = "test_agent"
        world.place_agent(agent_id, (5, 5))
        world.remove_agent(agent_id, (5, 5))

        tile = world.get_tile(5, 5)
        assert agent_id not in tile.occupants

    def test_move_agent_updates_both_tiles(self, world):
        """move_agent removes from old tile, adds to new tile."""
        agent_id = "test_agent"
        world.place_agent(agent_id, (5, 5))

        world.move_agent(agent_id, (5, 5), (6, 6))

        old_tile = world.get_tile(5, 5)
        new_tile = world.get_tile(6, 6)
        assert agent_id not in old_tile.occupants
        assert agent_id in new_tile.occupants

    def test_agents_on_tile(self, world):
        """agents_on_tile returns all agent IDs on a tile."""
        world.place_agent("agent1", (5, 5))
        world.place_agent("agent2", (5, 5))
        world.place_agent("agent3", (6, 6))

        agents = world.agents_on_tile(5, 5)
        assert len(agents) == 2
        assert "agent1" in agents
        assert "agent2" in agents
        assert "agent3" not in agents

    def test_agents_in_radius(self, world):
        """agents_in_radius returns all agents within radius."""
        world.place_agent("agent1", (8, 8))
        world.place_agent("agent2", (9, 8))
        world.place_agent("agent3", (15, 15))

        agents = world.agents_in_radius(8, 8, radius=2)
        assert "agent1" in agents
        assert "agent2" in agents
        assert "agent3" not in agents


class TestResourceMechanics:
    """Test resource harvesting and regeneration."""

    def test_tick_resources_calls_try_regen(self, world):
        """tick_resources attempts regeneration for all resources."""
        # Find a depleted berry bush
        berry_tile = None
        for row in world.tiles:
            for tile in row:
                for res in tile.resources:
                    if res.kind == "berry_bush" and res.quantity > 0:
                        berry_tile = tile
                        break
                if berry_tile:
                    break
            if berry_tile:
                break

        assert berry_tile is not None
        berry_res = None
        for res in berry_tile.resources:
            if res.kind == "berry_bush":
                berry_res = res
                break

        berry_res.harvest(berry_res.quantity)  # Deplete
        assert berry_res.quantity == 0

        # Tick many times — should regenerate
        for _ in range(200):
            world.tick_resources()
            if berry_res.quantity > 0:
                break

        assert berry_res.quantity > 0

    def test_harvest_reduces_quantity(self):
        """Resource.harvest reduces quantity and returns taken amount."""
        res = Resource(kind="berries", quantity=5, max_quantity=10, regen_rate=0.1)

        taken = res.harvest(3)

        assert taken == 3
        assert res.quantity == 2

    def test_harvest_limited_by_available(self):
        """Can't harvest more than available quantity."""
        res = Resource(kind="berries", quantity=2, max_quantity=10, regen_rate=0.1)

        taken = res.harvest(5)

        assert taken == 2
        assert res.quantity == 0

    def test_try_regen_increases_quantity(self):
        """try_regen can increase quantity (probabilistic)."""
        res = Resource(kind="berries", quantity=3, max_quantity=10, regen_rate=1.0)

        # With regen_rate=1.0, should always regen
        res.try_regen()

        assert res.quantity == 4

    def test_try_regen_respects_max_quantity(self):
        """try_regen doesn't exceed max_quantity."""
        res = Resource(kind="berries", quantity=10, max_quantity=10, regen_rate=1.0)

        res.try_regen()

        assert res.quantity == 10

    def test_forest_tiles_have_wood(self):
        """Forest tiles contain wood resources."""
        world = World(32, 32, seed=42)

        forest_count = 0
        wood_count = 0
        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.FOREST:
                    forest_count += 1
                    has_wood = any(r.kind == "wood" for r in tile.resources)
                    if has_wood:
                        wood_count += 1

        # Most forest tiles should have wood
        assert wood_count > 0
        assert wood_count / max(1, forest_count) > 0.5

    def test_water_tiles_have_water_source(self):
        """Water tiles contain water_source resources."""
        world = World(32, 32, seed=42)

        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.WATER:
                    has_water = any(r.kind == "water_source" for r in tile.resources)
                    assert has_water

    def test_rock_tiles_have_stone(self):
        """Rock tiles contain stone resources."""
        world = World(32, 32, seed=42)

        for row in world.tiles:
            for tile in row:
                if tile.type == TileType.ROCK:
                    has_stone = any(r.kind == "stone" for r in tile.resources)
                    assert has_stone

    def test_regen_multiplier_affects_regen_rate(self):
        """regen_multiplier scales resource regen rates."""
        # High regen world
        world_fast = World(16, 16, seed=42, regen_multiplier=2.0)
        world_slow = World(16, 16, seed=42, regen_multiplier=0.5)

        # Find berry bushes in both worlds
        berry_fast = None
        berry_slow = None
        for row in world_fast.tiles:
            for tile in row:
                for res in tile.resources:
                    if res.kind == "berry_bush" and berry_fast is None:
                        berry_fast = res
                        break
        for row in world_slow.tiles:
            for tile in row:
                for res in tile.resources:
                    if res.kind == "berry_bush" and berry_slow is None:
                        berry_slow = res
                        break

        if berry_fast and berry_slow:
            # Fast world should have higher regen rate
            assert berry_fast.regen_rate > berry_slow.regen_rate
