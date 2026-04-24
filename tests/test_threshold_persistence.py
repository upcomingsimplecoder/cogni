"""Tests for DecisionThresholds persistence and inheritance."""

from cogniarch.cognition.thresholds import DecisionThresholds


class TestDecisionThresholds:
    def test_default_values(self):
        t = DecisionThresholds()
        assert t.flee_threat == 0.5
        assert t.attack_aggression == 0.7

    def test_export_import_roundtrip(self):
        t = DecisionThresholds(flee_threat=0.3, attack_aggression=0.8)
        data = t.export_state()
        t2 = DecisionThresholds()
        t2.import_state(data)
        assert t2.flee_threat == 0.3
        assert t2.attack_aggression == 0.8

    def test_inherit_preserves_values_without_mutation(self):
        t = DecisionThresholds(flee_threat=0.3)
        child = t.inherit(mutation_rate=0.0)
        assert child.flee_threat == 0.3

    def test_inherit_with_mutation_changes_values(self):
        t = DecisionThresholds(flee_threat=0.5)
        # With 100% mutation rate, values should change
        children = [t.inherit(mutation_rate=1.0, mutation_std=0.1) for _ in range(20)]
        flee_values = [c.flee_threat for c in children]
        # At least some should differ
        assert len(set(round(v, 4) for v in flee_values)) > 1

    def test_inherit_respects_bounds(self):
        t = DecisionThresholds(flee_threat=0.95)
        for _ in range(50):
            child = t.inherit(mutation_rate=1.0, mutation_std=0.1)
            assert 0.1 <= child.flee_threat <= 0.95

    def test_two_instances_are_independent(self):
        t1 = DecisionThresholds()
        t2 = DecisionThresholds()
        t1.flee_threat = 0.2
        assert t2.flee_threat == 0.5  # unchanged

    def test_attempt_counts_persist(self):
        t = DecisionThresholds()
        t._attempt_counts["flee"] = 10
        data = t.export_state()
        t2 = DecisionThresholds()
        t2.import_state(data)
        assert t2._attempt_counts["flee"] == 10
