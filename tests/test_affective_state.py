"""Tests for AffectiveState — Functional Triad emotion model."""

import pytest

from cogniarch.cognition.affect import AffectiveState, _EVENT_DELTAS


class TestAffectiveStateInit:
    def test_default_dimensions(self):
        af = AffectiveState()
        assert af.threat_sensitivity == pytest.approx(0.1)
        assert af.reward_sensitivity == pytest.approx(0.3)
        assert af.social_bonding == pytest.approx(0.2)

    def test_default_regulation(self):
        af = AffectiveState()
        assert af.regulation_capacity == pytest.approx(1.0)

    def test_default_baselines_match_dimensions(self):
        af = AffectiveState()
        assert af.threat_baseline == pytest.approx(0.1)
        assert af.reward_baseline == pytest.approx(0.3)
        assert af.social_baseline == pytest.approx(0.2)

    def test_default_config(self):
        af = AffectiveState()
        assert af.base_decay_rate == pytest.approx(0.03)
        assert af.regulation_depletion_rate == pytest.approx(0.1)
        assert af.regulation_recovery_rate == pytest.approx(0.005)

    def test_custom_init_values(self):
        af = AffectiveState(threat_sensitivity=0.7, social_bonding=0.9, regulation_capacity=0.5)
        assert af.threat_sensitivity == pytest.approx(0.7)
        assert af.social_bonding == pytest.approx(0.9)
        assert af.regulation_capacity == pytest.approx(0.5)


class TestInitBaselines:
    def test_cautious_agent_high_threat_baseline(self):
        # risk_tolerance=0.1 → threat_baseline = 0.3 * (1 - 0.1) = 0.27
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.1, "curiosity": 0.5, "cooperation_tendency": 0.5})
        assert af.threat_baseline == pytest.approx(0.3 * 0.9)
        assert af.threat_sensitivity == pytest.approx(af.threat_baseline)

    def test_bold_agent_low_threat_baseline(self):
        # risk_tolerance=0.9 → threat_baseline = 0.3 * 0.1 = 0.03
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.9, "curiosity": 0.5, "cooperation_tendency": 0.5})
        assert af.threat_baseline == pytest.approx(0.3 * 0.1)
        assert af.threat_sensitivity == pytest.approx(af.threat_baseline)

    def test_curious_agent_high_reward_baseline(self):
        # curiosity=0.8 → reward_baseline = 0.2 + 0.2*0.8 = 0.36
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.5, "curiosity": 0.8, "cooperation_tendency": 0.5})
        assert af.reward_baseline == pytest.approx(0.2 + 0.2 * 0.8)
        assert af.reward_sensitivity == pytest.approx(af.reward_baseline)

    def test_cooperative_agent_high_social_baseline(self):
        # cooperation=1.0 → social_baseline = 0.1 + 0.2*1.0 = 0.3
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.5, "curiosity": 0.5, "cooperation_tendency": 1.0})
        assert af.social_baseline == pytest.approx(0.3)
        assert af.social_bonding == pytest.approx(0.3)

    def test_missing_traits_use_defaults(self):
        # All traits default to 0.5
        af = AffectiveState()
        af.init_baselines({})
        assert af.threat_baseline == pytest.approx(0.3 * 0.5)
        assert af.reward_baseline == pytest.approx(0.2 + 0.2 * 0.5)
        assert af.social_baseline == pytest.approx(0.1 + 0.2 * 0.5)

    def test_dimensions_set_to_baselines_after_init(self):
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.2, "curiosity": 0.7, "cooperation_tendency": 0.3})
        assert af.threat_sensitivity == pytest.approx(af.threat_baseline)
        assert af.reward_sensitivity == pytest.approx(af.reward_baseline)
        assert af.social_bonding == pytest.approx(af.social_baseline)

    def test_partial_traits_missing_one(self):
        # Only curiosity provided; risk_tolerance and cooperation_tendency default to 0.5
        af = AffectiveState()
        af.init_baselines({"curiosity": 1.0})
        assert af.threat_baseline == pytest.approx(0.3 * 0.5)
        assert af.reward_baseline == pytest.approx(0.2 + 0.2 * 1.0)
        assert af.social_baseline == pytest.approx(0.1 + 0.2 * 0.5)


class TestUpdateFromEvents:
    def test_attacked_increases_threat(self):
        af = AffectiveState()
        initial_threat = af.threat_sensitivity
        af.update_from_events(["attacked"])
        assert af.threat_sensitivity == pytest.approx(min(1.0, initial_threat + 0.3))

    def test_attacked_decreases_social_bonding(self):
        af = AffectiveState()
        initial_social = af.social_bonding
        af.update_from_events(["attacked"])
        assert af.social_bonding == pytest.approx(max(0.0, initial_social - 0.1))

    def test_shared_increases_social_bonding(self):
        af = AffectiveState()
        initial_social = af.social_bonding
        af.update_from_events(["shared"])
        assert af.social_bonding == pytest.approx(min(1.0, initial_social + 0.2))

    def test_shared_slightly_increases_reward(self):
        af = AffectiveState()
        initial_reward = af.reward_sensitivity
        af.update_from_events(["shared"])
        assert af.reward_sensitivity == pytest.approx(min(1.0, initial_reward + 0.05))

    def test_found_resources_increases_reward(self):
        af = AffectiveState()
        initial_reward = af.reward_sensitivity
        af.update_from_events(["found_resources"])
        assert af.reward_sensitivity == pytest.approx(min(1.0, initial_reward + 0.15))

    def test_nothing_happened_decreases_reward_and_social(self):
        af = AffectiveState()
        initial_reward = af.reward_sensitivity
        initial_social = af.social_bonding
        af.update_from_events(["nothing_happened"])
        assert af.reward_sensitivity == pytest.approx(max(0.0, initial_reward - 0.02))
        assert af.social_bonding == pytest.approx(max(0.0, initial_social - 0.01))

    def test_unknown_event_no_change(self):
        af = AffectiveState()
        before = af.export_state()
        # regulation_capacity will still tick (recovery), so only check dimensions
        af.update_from_events(["completely_unknown_event"])
        assert af.threat_sensitivity == pytest.approx(before["threat_sensitivity"])
        assert af.reward_sensitivity == pytest.approx(before["reward_sensitivity"])
        assert af.social_bonding == pytest.approx(before["social_bonding"])

    def test_multiple_events_accumulated(self):
        # attacked (+0.3 threat, -0.1 social) + found_resources (+0.15 reward)
        af = AffectiveState()
        t0, r0, s0 = af.threat_sensitivity, af.reward_sensitivity, af.social_bonding
        af.update_from_events(["attacked", "found_resources"])
        assert af.threat_sensitivity == pytest.approx(min(1.0, t0 + 0.3))
        assert af.reward_sensitivity == pytest.approx(min(1.0, r0 + 0.15))
        assert af.social_bonding == pytest.approx(max(0.0, s0 - 0.1))

    def test_clamping_at_upper_bound(self):
        af = AffectiveState(threat_sensitivity=0.95)
        af.update_from_events(["attacked"])  # +0.3 would exceed 1.0
        assert af.threat_sensitivity == pytest.approx(1.0)

    def test_clamping_at_lower_bound(self):
        af = AffectiveState(social_bonding=0.05)
        af.update_from_events(["attacked"])  # -0.1 would go below 0.0
        assert af.social_bonding == pytest.approx(0.0)

    def test_empty_events_list(self):
        af = AffectiveState()
        t0, r0, s0, reg0 = (
            af.threat_sensitivity,
            af.reward_sensitivity,
            af.social_bonding,
            af.regulation_capacity,
        )
        af.update_from_events([])
        assert af.threat_sensitivity == pytest.approx(t0)
        assert af.reward_sensitivity == pytest.approx(r0)
        assert af.social_bonding == pytest.approx(s0)
        # Only recovery should apply when no events
        assert af.regulation_capacity == pytest.approx(
            min(1.0, reg0 + af.regulation_recovery_rate)
        )


class TestRegulationDepletion:
    def test_events_deplete_regulation(self):
        af = AffectiveState(regulation_capacity=1.0)
        af.update_from_events(["attacked"])
        # attacked: |0.3| + |0.1| = 0.4 total delta * 0.1 depletion_rate = 0.04 depletion
        # then +0.005 recovery
        expected = min(1.0, 1.0 - 0.04 + 0.005)
        assert af.regulation_capacity == pytest.approx(expected)

    def test_regulation_clamps_at_zero(self):
        af = AffectiveState(regulation_capacity=0.0, regulation_recovery_rate=0.0)
        # Even heavy events can't push below 0
        af.update_from_events(["attacked"] * 20)
        assert af.regulation_capacity >= 0.0

    def test_regulation_clamps_at_one(self):
        af = AffectiveState(regulation_capacity=1.0, regulation_recovery_rate=0.1)
        # No events — only recovery, but already at 1.0
        af.update_from_events([])
        assert af.regulation_capacity == pytest.approx(1.0)

    def test_regulation_recovers_when_no_events(self):
        af = AffectiveState(regulation_capacity=0.5, regulation_recovery_rate=0.005)
        af.update_from_events([])
        assert af.regulation_capacity == pytest.approx(0.505)

    def test_depletion_proportional_to_delta_magnitude(self):
        # "shared" has deltas 0.05 + 0.2 = 0.25 total absolute delta
        # "attacked" has deltas 0.3 + 0.1 = 0.4 total absolute delta
        # attacked should deplete more than shared
        af_shared = AffectiveState(regulation_capacity=1.0)
        af_attacked = AffectiveState(regulation_capacity=1.0)
        af_shared.update_from_events(["shared"])
        af_attacked.update_from_events(["attacked"])
        assert af_attacked.regulation_capacity < af_shared.regulation_capacity


class TestDecay:
    def test_elevated_threat_decays_toward_baseline(self):
        af = AffectiveState(
            threat_sensitivity=0.9,
            threat_baseline=0.1,
            regulation_capacity=1.0,
            base_decay_rate=0.03,
        )
        af.decay()
        # effective_decay = 0.03 * (0.5 + 1.0 * 0.5) = 0.03
        effective_decay = 0.03 * (0.5 + 1.0 * 0.5)
        expected = 0.9 + (0.1 - 0.9) * effective_decay
        assert af.threat_sensitivity == pytest.approx(expected)

    def test_depressed_reward_decays_toward_baseline(self):
        af = AffectiveState(
            reward_sensitivity=0.0,
            reward_baseline=0.3,
            regulation_capacity=1.0,
            base_decay_rate=0.03,
        )
        af.decay()
        effective_decay = 0.03 * (0.5 + 1.0 * 0.5)
        expected = 0.0 + (0.3 - 0.0) * effective_decay
        assert af.reward_sensitivity == pytest.approx(expected)

    def test_social_bonding_decays_toward_baseline(self):
        af = AffectiveState(
            social_bonding=0.8,
            social_baseline=0.2,
            regulation_capacity=1.0,
            base_decay_rate=0.03,
        )
        af.decay()
        effective_decay = 0.03 * (0.5 + 1.0 * 0.5)
        expected = 0.8 + (0.2 - 0.8) * effective_decay
        assert af.social_bonding == pytest.approx(expected)

    def test_full_regulation_decays_faster_than_depleted(self):
        # Full regulation → effective_decay = 0.03 * 1.0 = 0.03
        # Half regulation → effective_decay = 0.03 * 0.75 = 0.0225
        af_full = AffectiveState(
            threat_sensitivity=0.9, threat_baseline=0.1,
            regulation_capacity=1.0, base_decay_rate=0.03,
        )
        af_low = AffectiveState(
            threat_sensitivity=0.9, threat_baseline=0.1,
            regulation_capacity=0.5, base_decay_rate=0.03,
        )
        af_full.decay()
        af_low.decay()
        # Both pull toward 0.1, so both decrease; full regulation moves further
        assert af_full.threat_sensitivity < af_low.threat_sensitivity

    def test_at_baseline_no_movement(self):
        af = AffectiveState(
            threat_sensitivity=0.1, threat_baseline=0.1,
            reward_sensitivity=0.3, reward_baseline=0.3,
            social_bonding=0.2, social_baseline=0.2,
            regulation_capacity=1.0,
        )
        af.decay()
        assert af.threat_sensitivity == pytest.approx(0.1)
        assert af.reward_sensitivity == pytest.approx(0.3)
        assert af.social_bonding == pytest.approx(0.2)

    def test_zero_regulation_slows_but_does_not_stop_decay(self):
        # effective_decay = 0.03 * (0.5 + 0.0 * 0.5) = 0.015
        af = AffectiveState(
            threat_sensitivity=0.9, threat_baseline=0.1,
            regulation_capacity=0.0, base_decay_rate=0.03,
        )
        af.decay()
        effective_decay = 0.03 * 0.5
        expected = 0.9 + (0.1 - 0.9) * effective_decay
        assert af.threat_sensitivity == pytest.approx(expected)


class TestComputeValence:
    def test_neutral_state(self):
        # (0.3 + 0.2 - 0.1) / 2 = 0.2
        af = AffectiveState()
        assert af.compute_valence() == pytest.approx(0.2)

    def test_high_threat_negative_valence(self):
        af = AffectiveState(threat_sensitivity=0.9, reward_sensitivity=0.1, social_bonding=0.1)
        # (0.1 + 0.1 - 0.9) / 2 = -0.35
        assert af.compute_valence() == pytest.approx(-0.35)

    def test_high_reward_and_social_positive_valence(self):
        af = AffectiveState(threat_sensitivity=0.0, reward_sensitivity=0.8, social_bonding=0.9)
        # (0.8 + 0.9 - 0.0) / 2 = 0.85
        assert af.compute_valence() == pytest.approx(0.85)

    def test_balanced_state_moderate_valence(self):
        af = AffectiveState(threat_sensitivity=0.5, reward_sensitivity=0.5, social_bonding=0.5)
        # (0.5 + 0.5 - 0.5) / 2 = 0.25
        assert af.compute_valence() == pytest.approx(0.25)

    def test_valence_formula_exact(self):
        af = AffectiveState(threat_sensitivity=0.3, reward_sensitivity=0.6, social_bonding=0.4)
        expected = (0.6 + 0.4 - 0.3) / 2.0
        assert af.compute_valence() == pytest.approx(expected)


class TestCognitiveStateProtocol:
    def test_state_type(self):
        af = AffectiveState()
        assert af.state_type() == "affective"

    def test_export_contains_all_fields(self):
        af = AffectiveState()
        exported = af.export_state()
        expected_keys = {
            "threat_sensitivity",
            "reward_sensitivity",
            "social_bonding",
            "regulation_capacity",
            "threat_baseline",
            "reward_baseline",
            "social_baseline",
            "base_decay_rate",
            "regulation_depletion_rate",
            "regulation_recovery_rate",
        }
        assert set(exported.keys()) == expected_keys

    def test_export_values_match_state(self):
        af = AffectiveState(
            threat_sensitivity=0.7,
            reward_sensitivity=0.4,
            social_bonding=0.6,
            regulation_capacity=0.8,
        )
        exported = af.export_state()
        assert exported["threat_sensitivity"] == pytest.approx(0.7)
        assert exported["reward_sensitivity"] == pytest.approx(0.4)
        assert exported["social_bonding"] == pytest.approx(0.6)
        assert exported["regulation_capacity"] == pytest.approx(0.8)

    def test_export_import_roundtrip_default(self):
        af = AffectiveState()
        exported = af.export_state()
        af2 = AffectiveState()
        af2.import_state(exported)
        assert af2.threat_sensitivity == pytest.approx(af.threat_sensitivity)
        assert af2.reward_sensitivity == pytest.approx(af.reward_sensitivity)
        assert af2.social_bonding == pytest.approx(af.social_bonding)
        assert af2.regulation_capacity == pytest.approx(af.regulation_capacity)
        assert af2.threat_baseline == pytest.approx(af.threat_baseline)
        assert af2.reward_baseline == pytest.approx(af.reward_baseline)
        assert af2.social_baseline == pytest.approx(af.social_baseline)
        assert af2.base_decay_rate == pytest.approx(af.base_decay_rate)
        assert af2.regulation_depletion_rate == pytest.approx(af.regulation_depletion_rate)
        assert af2.regulation_recovery_rate == pytest.approx(af.regulation_recovery_rate)

    def test_export_import_roundtrip_modified_state(self):
        af = AffectiveState()
        af.init_baselines({"risk_tolerance": 0.1, "curiosity": 0.9, "cooperation_tendency": 0.8})
        af.update_from_events(["attacked", "found_resources", "shared"])
        af.decay()

        exported = af.export_state()
        af2 = AffectiveState()
        af2.import_state(exported)

        assert af2.threat_sensitivity == pytest.approx(af.threat_sensitivity)
        assert af2.reward_sensitivity == pytest.approx(af.reward_sensitivity)
        assert af2.social_bonding == pytest.approx(af.social_bonding)
        assert af2.regulation_capacity == pytest.approx(af.regulation_capacity)
        assert af2.threat_baseline == pytest.approx(af.threat_baseline)
        assert af2.reward_baseline == pytest.approx(af.reward_baseline)
        assert af2.social_baseline == pytest.approx(af.social_baseline)

    def test_import_missing_keys_uses_defaults(self):
        af = AffectiveState()
        af.import_state({})  # empty dict → all defaults
        assert af.threat_sensitivity == pytest.approx(0.1)
        assert af.reward_sensitivity == pytest.approx(0.3)
        assert af.social_bonding == pytest.approx(0.2)
        assert af.regulation_capacity == pytest.approx(1.0)
        assert af.base_decay_rate == pytest.approx(0.03)

    def test_satisfies_cognitive_state_protocol(self):
        from cogniarch.awareness.cognitive_state import CognitiveState
        af = AffectiveState()
        assert isinstance(af, CognitiveState)
