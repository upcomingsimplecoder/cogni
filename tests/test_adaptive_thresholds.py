"""Tests for adaptive decision threshold learning mechanism."""


class TestComputeThresholdReward:
    """Test the composite reward computation."""

    def test_immediate_only(self):
        from cogniarch.simulation.engine import SimulationEngine

        reward = SimulationEngine._compute_threshold_reward(5.0, None, None)
        # needs_delta=5.0 → immediate = min(1.0, 5/10) = 0.5
        # only immediate available: reward = 0.5
        assert abs(reward - 0.5) < 0.01

    def test_all_signals(self):
        from cogniarch.simulation.engine import SimulationEngine

        reward = SimulationEngine._compute_threshold_reward(
            needs_delta_sum=10.0,  # immediate = 1.0
            fitness_delta=0.2,  # delayed = 1.0
            threat_error=0.0,  # calibration = 1.0
        )
        # All positive: (0.5*1.0 + 0.3*1.0 + 0.2*1.0) / 1.0 = 1.0
        assert abs(reward - 1.0) < 0.01

    def test_negative_needs_delta(self):
        from cogniarch.simulation.engine import SimulationEngine

        reward = SimulationEngine._compute_threshold_reward(-10.0, None, None)
        assert reward < 0

    def test_zero_needs_delta(self):
        from cogniarch.simulation.engine import SimulationEngine

        reward = SimulationEngine._compute_threshold_reward(0.0, None, None)
        assert abs(reward) < 0.01


class TestGoalToThresholdAction:
    def test_flee_maps(self):
        from cogniarch.simulation.engine import SimulationEngine

        assert SimulationEngine._goal_to_threshold_action("flee") == "flee"

    def test_share_maps(self):
        from cogniarch.simulation.engine import SimulationEngine

        assert SimulationEngine._goal_to_threshold_action("share_resources") == "share"

    def test_unknown_returns_none(self):
        from cogniarch.simulation.engine import SimulationEngine

        assert SimulationEngine._goal_to_threshold_action("rest") is None

    def test_cultural_not_mapped(self):
        from cogniarch.simulation.engine import SimulationEngine

        assert SimulationEngine._goal_to_threshold_action("cultural_share") is None


class TestConfigDefaults:
    def test_threshold_learning_disabled_by_default(self):
        from cogniarch.config import SimulationConfig

        config = SimulationConfig()
        assert config.threshold_learning_enabled is False

    def test_threshold_hyperparameters(self):
        from cogniarch.config import SimulationConfig

        config = SimulationConfig()
        assert config.threshold_base_learning_rate == 0.15
        assert config.threshold_decay_halflife == 30.0
        assert config.threshold_min_samples == 2
        assert config.threshold_lower_bound == 0.10
        assert config.threshold_upper_bound == 0.95


class TestThresholdLearningToggle:
    def test_can_enable_threshold_learning(self):
        from cogniarch.config import SimulationConfig

        config = SimulationConfig(threshold_learning_enabled=True)
        assert config.threshold_learning_enabled is True

    def test_engine_calls_update_when_enabled(self):
        """Verify the engine's threshold update path is wired correctly."""
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        config = SimulationConfig(
            threshold_learning_enabled=True,
            world_width=16,
            world_height=16,
            max_ticks=10,
            num_agents=2,
            seed=42,
        )
        engine = SimulationEngine(config)
        engine.setup_multi_agent()

        # Run a few ticks
        for _ in range(10):
            if engine.is_over():
                break
            engine.step_all()

        # Verify thresholds were touched (attempt_counts should be non-empty for at least one agent)
        from cogniarch.awareness.architecture import unwrap_to_personality

        any_touched = False
        for agent in engine.registry.all_agents():
            loop = engine.registry.get_awareness_loop(agent.agent_id)
            if loop:
                personality = unwrap_to_personality(loop.strategy)
                if personality and personality.thresholds._attempt_counts:
                    any_touched = True
                    break

        assert any_touched, "Expected threshold learning to record at least one attempt in 10 ticks"
