"""Tests for BeliefState — Bayesian belief tracking."""

import pytest

from cogniarch.cognition.beliefs import (
    MAX_AGENT_BELIEFS,
    MAX_TILE_BELIEFS,
    BeliefState,
    beta_mean,
    beta_variance,
)


class TestBeliefStateInit:
    def test_empty_init(self):
        bs = BeliefState()
        assert bs.agent_hostility == {}
        assert bs.resource_richness == {}
        assert bs.entropy == 1.0
        assert bs.threat_variance == 0.25

    def test_custom_prior(self):
        bs = BeliefState(prior_alpha=2.0, prior_beta=3.0)
        assert bs.prior_alpha == 2.0
        assert bs.prior_beta == 3.0


class TestObserveAgentAction:
    def test_direct_attack_increases_hostility(self):
        bs = BeliefState()
        bs.observe_agent_action("agent_1", "attack", target_is_self=True, tick=1)
        a, b = bs.agent_hostility["agent_1"]
        assert a == 1.0 + 1.0  # prior_alpha + direct attack
        assert b == 1.0  # prior_beta unchanged

    def test_observed_attack_weaker_than_direct(self):
        bs = BeliefState()
        bs.observe_agent_action("agent_1", "attack", target_is_self=False, tick=1)
        a, b = bs.agent_hostility["agent_1"]
        assert a == 1.0 + 0.5  # prior_alpha + observed attack
        assert b == 1.0

    def test_give_increases_friendly(self):
        bs = BeliefState()
        bs.observe_agent_action("agent_1", "give", target_is_self=False, tick=1)
        a, b = bs.agent_hostility["agent_1"]
        assert a == 1.0
        assert b == 1.0 + 1.0

    def test_socialize_mild_friendly(self):
        bs = BeliefState()
        bs.observe_agent_action("agent_1", "socialize", target_is_self=False, tick=1)
        a, b = bs.agent_hostility["agent_1"]
        assert a == 1.0
        assert b == 1.0 + 0.3

    def test_neutral_actions_no_update(self):
        bs = BeliefState()
        for action in ("move", "gather", "rest", ""):
            bs.observe_agent_action("agent_1", action, target_is_self=False, tick=1)
        assert "agent_1" not in bs.agent_hostility

    def test_updates_last_seen(self):
        bs = BeliefState()
        bs.observe_agent_action("agent_1", "attack", target_is_self=True, tick=42)
        assert bs.agent_last_seen["agent_1"] == 42

    def test_cumulative_evidence(self):
        bs = BeliefState()
        bs.observe_agent_action("a1", "attack", target_is_self=True, tick=1)
        bs.observe_agent_action("a1", "attack", target_is_self=True, tick=2)
        a, b = bs.agent_hostility["a1"]
        assert a == 1.0 + 2.0
        assert b == 1.0


class TestObserveTile:
    def test_resource_present(self):
        bs = BeliefState()
        bs.observe_tile((5, 5), True, tick=1)
        a, b = bs.resource_richness[(5, 5)]
        assert a == 1.0 + 1.0
        assert b == 1.0

    def test_resource_absent(self):
        bs = BeliefState()
        bs.observe_tile((5, 5), False, tick=1)
        a, b = bs.resource_richness[(5, 5)]
        assert a == 1.0
        assert b == 1.0 + 1.0

    def test_updates_last_seen(self):
        bs = BeliefState()
        bs.observe_tile((3, 4), True, tick=99)
        assert bs.tile_last_seen[(3, 4)] == 99


class TestDecay:
    def test_decay_pulls_toward_prior(self):
        bs = BeliefState(decay_rate=0.1)
        bs.agent_hostility["a1"] = (5.0, 1.0)
        bs.decay()
        a, b = bs.agent_hostility["a1"]
        assert a == pytest.approx(5.0 * 0.9 + 1.0 * 0.1)
        assert b == pytest.approx(1.0 * 0.9 + 1.0 * 0.1)

    def test_decay_rate_zero_no_change(self):
        bs = BeliefState(decay_rate=0.0)
        bs.agent_hostility["a1"] = (5.0, 1.0)
        bs.decay()
        assert bs.agent_hostility["a1"] == (5.0, 1.0)

    def test_decay_applies_to_tiles(self):
        bs = BeliefState(decay_rate=0.1)
        bs.resource_richness[(5, 5)] = (5.0, 1.0)
        bs.decay()
        a, b = bs.resource_richness[(5, 5)]
        assert a < 5.0
        assert a == pytest.approx(5.0 * 0.9 + 1.0 * 0.1)


class TestEntropy:
    def test_empty_beliefs_max_entropy(self):
        bs = BeliefState()
        assert bs.compute_entropy() == 1.0

    def test_high_evidence_low_entropy(self):
        bs = BeliefState()
        bs.agent_hostility["a1"] = (50.0, 1.0)
        entropy = bs.compute_entropy()
        assert entropy < 0.5

    def test_uniform_prior_high_entropy(self):
        bs = BeliefState()
        bs.agent_hostility["a1"] = (1.0, 1.0)
        entropy = bs.compute_entropy()
        assert entropy > 0.5


class TestThreatVariance:
    def test_empty_beliefs_max_variance(self):
        bs = BeliefState()
        assert bs.compute_threat_variance() == 0.25

    def test_high_evidence_low_variance(self):
        bs = BeliefState()
        bs.agent_hostility["a1"] = (50.0, 50.0)
        var = bs.compute_threat_variance()
        assert var < 0.01

    def test_uniform_prior_variance(self):
        bs = BeliefState()
        bs.agent_hostility["a1"] = (1.0, 1.0)
        var = bs.compute_threat_variance()
        assert var == pytest.approx(1.0 / 12.0, abs=0.001)


class TestEviction:
    def test_evict_agents_at_cap(self):
        bs = BeliefState()
        for i in range(MAX_AGENT_BELIEFS + 5):
            bs.observe_agent_action(f"agent_{i}", "attack", target_is_self=True, tick=i)
        bs.evict_stale()
        assert len(bs.agent_hostility) <= MAX_AGENT_BELIEFS
        assert "agent_0" not in bs.agent_hostility
        assert f"agent_{MAX_AGENT_BELIEFS + 4}" in bs.agent_hostility

    def test_evict_tiles_at_cap(self):
        bs = BeliefState()
        for i in range(MAX_TILE_BELIEFS + 5):
            bs.observe_tile((i, 0), True, tick=i)
        bs.evict_stale()
        assert len(bs.resource_richness) <= MAX_TILE_BELIEFS

    def test_no_eviction_under_cap(self):
        bs = BeliefState()
        bs.observe_agent_action("a1", "attack", target_is_self=True, tick=1)
        bs.observe_agent_action("a2", "give", target_is_self=False, tick=2)
        bs.evict_stale()
        assert len(bs.agent_hostility) == 2


class TestSerialization:
    def test_export_import_roundtrip(self):
        bs = BeliefState(prior_alpha=2.0, decay_rate=0.05)
        bs.observe_agent_action("a1", "attack", target_is_self=True, tick=10)
        bs.observe_tile((3, 4), True, tick=10)
        bs.entropy = 0.7
        bs.threat_variance = 0.15

        exported = bs.export_state()
        bs2 = BeliefState()
        bs2.import_state(exported)

        assert bs2.agent_hostility["a1"] == bs.agent_hostility["a1"]
        assert bs2.resource_richness[(3, 4)] == bs.resource_richness[(3, 4)]
        assert bs2.entropy == 0.7
        assert bs2.threat_variance == 0.15
        assert bs2.prior_alpha == 2.0
        assert bs2.decay_rate == 0.05

    def test_state_type(self):
        bs = BeliefState()
        assert bs.state_type() == "bayesian"

    def test_satisfies_cognitive_state_protocol(self):
        from cogniarch.awareness.cognitive_state import CognitiveState
        bs = BeliefState()
        assert isinstance(bs, CognitiveState)


class TestBetaHelpers:
    def test_beta_mean_uniform(self):
        assert beta_mean(1.0, 1.0) == 0.5

    def test_beta_mean_skewed(self):
        assert beta_mean(9.0, 1.0) == 0.9

    def test_beta_variance_uniform(self):
        assert beta_variance(1.0, 1.0) == pytest.approx(1.0 / 12.0, abs=0.001)

    def test_beta_variance_concentrated(self):
        var = beta_variance(50.0, 50.0)
        assert var < 0.01
