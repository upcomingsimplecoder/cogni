"""Tests for SocialMemory system.

Tests relationship tracking, trust updates (asymmetric +0.05/-0.15),
ally/enemy thresholds, resource flow tracking, and interaction flags.
"""

from cogniarch.memory.social import SocialMemory, Relationship
from cogniarch.agents.identity import AgentID


class TestRelationshipCreation:
    """Test relationship creation and retrieval."""

    def test_get_or_create_new_relationship(self, social_memory):
        """get_or_create creates new relationship if not exists."""
        agent_id = AgentID("friend")

        rel = social_memory.get_or_create(agent_id)

        assert rel is not None
        assert rel.other_agent_id == agent_id
        assert rel.trust == 0.5  # Default neutral trust
        assert rel.interaction_count == 0

    def test_get_or_create_existing_relationship(self, social_memory):
        """get_or_create returns existing relationship."""
        agent_id = AgentID("friend")

        rel1 = social_memory.get_or_create(agent_id)
        rel1.trust = 0.8
        rel2 = social_memory.get_or_create(agent_id)

        assert rel1 is rel2
        assert rel2.trust == 0.8

    def test_get_returns_none_if_not_exists(self, social_memory):
        """get returns None for unknown agent."""
        agent_id = AgentID("unknown")

        rel = social_memory.get(agent_id)

        assert rel is None

    def test_get_returns_existing_relationship(self, social_memory):
        """get returns existing relationship."""
        agent_id = AgentID("friend")
        social_memory.get_or_create(agent_id)

        rel = social_memory.get(agent_id)

        assert rel is not None
        assert rel.other_agent_id == agent_id


class TestTrustUpdates:
    """Test trust update mechanics (asymmetric)."""

    def test_positive_event_increases_trust(self, social_memory):
        """Positive events increase trust by +0.05."""
        agent_id = AgentID("friend")
        rel = social_memory.get_or_create(agent_id)
        initial_trust = rel.trust

        rel.update_trust("gave_resource", positive=True, tick=10)

        assert rel.trust == initial_trust + 0.05
        assert rel.interaction_count == 1
        assert rel.last_interaction_tick == 10

    def test_negative_event_decreases_trust(self, social_memory):
        """Negative events decrease trust by -0.15 (asymmetric)."""
        agent_id = AgentID("enemy")
        rel = social_memory.get_or_create(agent_id)
        initial_trust = rel.trust

        rel.update_trust("attacked", positive=False, tick=15)

        assert rel.trust == initial_trust - 0.15
        assert rel.interaction_count == 1

    def test_trust_asymmetry(self, social_memory):
        """Trust decreases faster than it increases (asymmetric)."""
        agent_id = AgentID("other")
        rel = social_memory.get_or_create(agent_id)

        # Three positive events = +0.15
        for i in range(3):
            rel.update_trust("helped", True, tick=i)
        trust_after_positive = rel.trust

        # One negative event = -0.15
        rel.update_trust("attacked", False, tick=10)

        # Should cancel out to original 0.5 (use approx for floating point)
        assert abs(rel.trust - 0.5) < 0.001
        assert trust_after_positive > 0.5

    def test_trust_capped_at_1(self, social_memory):
        """Trust cannot exceed 1.0."""
        agent_id = AgentID("best_friend")
        rel = social_memory.get_or_create(agent_id)
        rel.trust = 0.98

        rel.update_trust("helped", True)

        assert rel.trust == 1.0

    def test_trust_floored_at_0(self, social_memory):
        """Trust cannot go below 0.0."""
        agent_id = AgentID("enemy")
        rel = social_memory.get_or_create(agent_id)
        rel.trust = 0.1

        rel.update_trust("attacked", False)

        assert rel.trust == 0.0

    def test_attack_sets_flag(self, social_memory):
        """Attack event sets was_attacked_by flag."""
        agent_id = AgentID("attacker")
        rel = social_memory.get_or_create(agent_id)

        rel.update_trust("attacked", False)

        assert rel.was_attacked_by is True

    def test_help_sets_flag(self, social_memory):
        """Help events set was_helped_by flag."""
        agent_id = AgentID("helper")
        rel = social_memory.get_or_create(agent_id)

        rel.update_trust("gave_resource", True)

        assert rel.was_helped_by is True

    def test_shared_info_sets_flag(self, social_memory):
        """shared_info event sets was_helped_by flag."""
        agent_id = AgentID("helper")
        rel = social_memory.get_or_create(agent_id)

        rel.update_trust("shared_info", True)

        assert rel.was_helped_by is True


class TestResourceFlow:
    """Test resource flow tracking."""

    def test_update_resource_flow_positive(self, social_memory):
        """update_resource_flow tracks resources given."""
        agent_id = AgentID("recipient")
        rel = social_memory.get_or_create(agent_id)

        rel.update_resource_flow(5)

        assert rel.net_resources_given == 5

    def test_update_resource_flow_negative(self, social_memory):
        """update_resource_flow tracks resources received (negative)."""
        agent_id = AgentID("donor")
        rel = social_memory.get_or_create(agent_id)

        rel.update_resource_flow(-3)

        assert rel.net_resources_given == -3

    def test_update_resource_flow_accumulates(self, social_memory):
        """update_resource_flow accumulates over time."""
        agent_id = AgentID("trader")
        rel = social_memory.get_or_create(agent_id)

        rel.update_resource_flow(10)  # Gave 10
        rel.update_resource_flow(-3)  # Received 3
        rel.update_resource_flow(2)   # Gave 2

        assert rel.net_resources_given == 9  # Net: gave 9


class TestAllyEnemyQueries:
    """Test ally/enemy threshold queries."""

    def test_allies_above_threshold(self, social_memory):
        """allies returns relationships with trust >= threshold."""
        agent_a = AgentID("ally_1")
        agent_b = AgentID("ally_2")
        agent_c = AgentID("neutral")

        social_memory.get_or_create(agent_a).trust = 0.8
        social_memory.get_or_create(agent_b).trust = 0.75
        social_memory.get_or_create(agent_c).trust = 0.5

        allies = social_memory.allies(threshold=0.7)

        assert len(allies) == 2
        ally_ids = [a.other_agent_id for a in allies]
        assert agent_a in ally_ids
        assert agent_b in ally_ids

    def test_enemies_below_threshold(self, social_memory):
        """enemies returns relationships with trust <= threshold."""
        agent_a = AgentID("enemy_1")
        agent_b = AgentID("enemy_2")
        agent_c = AgentID("neutral")

        social_memory.get_or_create(agent_a).trust = 0.1
        social_memory.get_or_create(agent_b).trust = 0.25
        social_memory.get_or_create(agent_c).trust = 0.5

        enemies = social_memory.enemies(threshold=0.3)

        assert len(enemies) == 2
        enemy_ids = [e.other_agent_id for e in enemies]
        assert agent_a in enemy_ids
        assert agent_b in enemy_ids

    def test_most_trusted(self, social_memory):
        """most_trusted returns relationship with highest trust."""
        agent_a = AgentID("a")
        agent_b = AgentID("b")
        agent_c = AgentID("c")

        social_memory.get_or_create(agent_a).trust = 0.6
        social_memory.get_or_create(agent_b).trust = 0.9
        social_memory.get_or_create(agent_c).trust = 0.4

        most_trusted = social_memory.most_trusted()

        assert most_trusted is not None
        assert most_trusted.other_agent_id == agent_b
        assert most_trusted.trust == 0.9

    def test_most_trusted_empty(self, social_memory):
        """most_trusted returns None when no relationships."""
        assert social_memory.most_trusted() is None

    def test_least_trusted(self, social_memory):
        """least_trusted returns relationship with lowest trust."""
        agent_a = AgentID("a")
        agent_b = AgentID("b")
        agent_c = AgentID("c")

        social_memory.get_or_create(agent_a).trust = 0.6
        social_memory.get_or_create(agent_b).trust = 0.1
        social_memory.get_or_create(agent_c).trust = 0.4

        least_trusted = social_memory.least_trusted()

        assert least_trusted is not None
        assert least_trusted.other_agent_id == agent_b
        assert least_trusted.trust == 0.1

    def test_least_trusted_empty(self, social_memory):
        """least_trusted returns None when no relationships."""
        assert social_memory.least_trusted() is None


class TestSocialMemoryProperties:
    """Test social memory property accessors."""

    def test_known_agents(self, social_memory):
        """known_agents returns all tracked agent IDs."""
        agent_a = AgentID("a")
        agent_b = AgentID("b")
        agent_c = AgentID("c")

        social_memory.get_or_create(agent_a)
        social_memory.get_or_create(agent_b)
        social_memory.get_or_create(agent_c)

        known = social_memory.known_agents()

        assert len(known) == 3
        assert agent_a in known
        assert agent_b in known
        assert agent_c in known

    def test_relationship_count(self, social_memory):
        """relationship_count returns number of tracked relationships."""
        assert social_memory.relationship_count == 0

        for i in range(5):
            social_memory.get_or_create(AgentID(f"agent_{i}"))

        assert social_memory.relationship_count == 5
