"""Tests that PlanMonitor is wired into HierarchicalPlanner."""
from __future__ import annotations

from cogniarch.planning.monitor import PlanMonitor
from cogniarch.planning.planner import HierarchicalPlanner


class TestPlanMonitorWiring:
    """Test PlanMonitor receives data from HierarchicalPlanner."""

    def test_planner_has_monitor(self):
        planner = HierarchicalPlanner(agent_id="test_agent")
        assert hasattr(planner, "monitor")
        assert isinstance(planner.monitor, PlanMonitor)

    def test_monitor_starts_empty(self):
        planner = HierarchicalPlanner(agent_id="test_agent")
        stats = planner.monitor.planning_stats
        assert stats["total_plans"] == 0
        assert stats["completed_goals"] == 0
        assert stats["failed_goals"] == 0
