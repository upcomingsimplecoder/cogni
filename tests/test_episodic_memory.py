"""Tests for EpisodicMemory system.

Tests episode recording, retrieval, success rate calculation,
location-based queries, interaction tracking, and rolling window behavior.
"""

from cogniarch.memory.episodic import EpisodicMemory, Episode, InteractionOutcome
from cogniarch.agents.identity import AgentID


class TestEpisodeRecording:
    """Test episode recording and storage."""

    def test_record_episode_stores_data(self, episodic_memory):
        """record_episode stores episode with all fields."""
        episodic_memory.record_episode(
            tick=10,
            action_type="gather",
            target="berry_bush",
            success=True,
            needs_delta={"hunger": 5.0},
            location=(5, 7),
        )

        episodes = episodic_memory.recent_episodes(1)
        assert len(episodes) == 1
        ep = episodes[0]
        assert ep.tick == 10
        assert ep.action_type == "gather"
        assert ep.target == "berry_bush"
        assert ep.success is True
        assert ep.needs_delta == {"hunger": 5.0}
        assert ep.location == (5, 7)

    def test_record_multiple_episodes(self, episodic_memory):
        """Multiple episodes stored in order."""
        for i in range(5):
            episodic_memory.record_episode(
                tick=i, action_type="move", target=None, success=True
            )

        episodes = episodic_memory.recent_episodes(5)
        assert len(episodes) == 5
        assert [ep.tick for ep in episodes] == [0, 1, 2, 3, 4]

    def test_record_episode_with_agent_interaction(self, episodic_memory):
        """record_episode stores involved_agent."""
        agent_id = AgentID("other")
        episodic_memory.record_episode(
            tick=15,
            action_type="give",
            target="berries",
            success=True,
            involved_agent=agent_id,
        )

        episodes = episodic_memory.recent_episodes(1)
        assert episodes[0].involved_agent == agent_id

    def test_max_episodes_rolling_window(self, episodic_memory):
        """Only MAX_EPISODES are kept (oldest evicted)."""
        max_eps = EpisodicMemory.MAX_EPISODES

        # Record more than max
        for i in range(max_eps + 50):
            episodic_memory.record_episode(
                tick=i, action_type="wait", target=None, success=True
            )

        assert episodic_memory.episode_count == max_eps
        # Oldest episodes (0-49) should be gone
        episodes = list(episodic_memory._episodes)
        assert episodes[0].tick == 50


class TestEpisodeRetrieval:
    """Test episode retrieval methods."""

    def test_recent_episodes_returns_last_n(self, episodic_memory):
        """recent_episodes returns last N episodes."""
        for i in range(20):
            episodic_memory.record_episode(
                tick=i, action_type="wait", target=None, success=True
            )

        recent = episodic_memory.recent_episodes(5)
        assert len(recent) == 5
        assert [ep.tick for ep in recent] == [15, 16, 17, 18, 19]

    def test_recent_episodes_fewer_than_n(self, episodic_memory):
        """recent_episodes handles case when fewer than N episodes exist."""
        episodic_memory.record_episode(
            tick=1, action_type="move", target=None, success=True
        )

        recent = episodic_memory.recent_episodes(10)
        assert len(recent) == 1

    def test_success_rate_calculation(self, episodic_memory):
        """success_rate calculates percentage of successful actions."""
        for i in range(10):
            episodic_memory.record_episode(
                tick=i, action_type="gather", target="berries", success=i % 2 == 0
            )

        rate = episodic_memory.success_rate("gather")
        assert rate == 0.5  # 5 successes out of 10

    def test_success_rate_no_data_returns_neutral(self, episodic_memory):
        """success_rate returns 0.5 when no data available."""
        rate = episodic_memory.success_rate("nonexistent_action")
        assert rate == 0.5

    def test_success_rate_windowed(self, episodic_memory):
        """success_rate only considers recent window."""
        # Record 30 episodes: first 20 fail, last 10 succeed
        for i in range(30):
            episodic_memory.record_episode(
                tick=i, action_type="move", target=None, success=(i >= 20)
            )

        # Window of 20 should see last 20 episodes (10 failures, 10 successes)
        rate = episodic_memory.success_rate("move", window=20)
        assert rate == 0.5

    def test_episodes_at_location(self, episodic_memory):
        """episodes_at_location returns episodes near a location."""
        episodic_memory.record_episode(
            tick=1, action_type="gather", target=None, success=True, location=(5, 5)
        )
        episodic_memory.record_episode(
            tick=2, action_type="move", target=None, success=True, location=(6, 6)
        )
        episodic_memory.record_episode(
            tick=3, action_type="wait", target=None, success=True, location=(15, 15)
        )

        nearby = episodic_memory.episodes_at_location((5, 5), radius=2)
        assert len(nearby) == 2  # (5,5) and (6,6) are within radius 2
        assert nearby[0].location == (5, 5)
        assert nearby[1].location == (6, 6)

    def test_episodes_at_location_radius(self, episodic_memory):
        """episodes_at_location respects radius parameter."""
        episodic_memory.record_episode(
            tick=1, action_type="a", target=None, success=True, location=(10, 10)
        )
        episodic_memory.record_episode(
            tick=2, action_type="b", target=None, success=True, location=(11, 10)
        )
        episodic_memory.record_episode(
            tick=3, action_type="c", target=None, success=True, location=(13, 10)
        )

        nearby = episodic_memory.episodes_at_location((10, 10), radius=1)
        assert len(nearby) == 2  # (10,10) and (11,10)


class TestInteractionTracking:
    """Test social interaction tracking."""

    def test_record_interaction(self, episodic_memory):
        """record_interaction stores interaction outcome."""
        agent_id = AgentID("friend")
        outcome = InteractionOutcome(
            other_agent_id=agent_id,
            tick=20,
            was_positive=True,
            interaction_type="gave_resource",
        )

        episodic_memory.record_interaction(outcome)

        interactions = episodic_memory.recent_interactions(1)
        assert len(interactions) == 1
        assert interactions[0].other_agent_id == agent_id
        assert interactions[0].was_positive is True

    def test_recent_interactions_returns_last_n(self, episodic_memory):
        """recent_interactions returns last N interactions."""
        agent_id = AgentID("other")
        for i in range(10):
            outcome = InteractionOutcome(
                other_agent_id=agent_id, tick=i, was_positive=True, interaction_type="test"
            )
            episodic_memory.record_interaction(outcome)

        recent = episodic_memory.recent_interactions(3)
        assert len(recent) == 3
        assert [i.tick for i in recent] == [7, 8, 9]

    def test_interactions_with_specific_agent(self, episodic_memory):
        """interactions_with filters by agent ID."""
        agent_a = AgentID("agent_a")
        agent_b = AgentID("agent_b")

        episodic_memory.record_interaction(
            InteractionOutcome(agent_a, 1, True, "shared_info")
        )
        episodic_memory.record_interaction(
            InteractionOutcome(agent_b, 2, False, "attacked")
        )
        episodic_memory.record_interaction(
            InteractionOutcome(agent_a, 3, True, "gave_resource")
        )

        interactions_a = episodic_memory.interactions_with(agent_a)
        assert len(interactions_a) == 2
        assert all(i.other_agent_id == agent_a for i in interactions_a)

    def test_max_interactions_rolling_window(self, episodic_memory):
        """Only MAX_INTERACTIONS are kept (oldest evicted)."""
        max_int = EpisodicMemory.MAX_INTERACTIONS
        agent_id = AgentID("other")

        for i in range(max_int + 20):
            outcome = InteractionOutcome(agent_id, i, True, "test")
            episodic_memory.record_interaction(outcome)

        assert episodic_memory.interaction_count == max_int
        # Oldest interactions should be gone
        interactions = list(episodic_memory._interaction_log)
        assert interactions[0].tick == 20


class TestMemoryProperties:
    """Test memory property accessors."""

    def test_episode_count(self, episodic_memory):
        """episode_count returns number of stored episodes."""
        assert episodic_memory.episode_count == 0

        for i in range(15):
            episodic_memory.record_episode(
                tick=i, action_type="wait", target=None, success=True
            )

        assert episodic_memory.episode_count == 15

    def test_interaction_count(self, episodic_memory):
        """interaction_count returns number of stored interactions."""
        assert episodic_memory.interaction_count == 0

        agent_id = AgentID("other")
        for i in range(7):
            episodic_memory.record_interaction(
                InteractionOutcome(agent_id, i, True, "test")
            )

        assert episodic_memory.interaction_count == 7
