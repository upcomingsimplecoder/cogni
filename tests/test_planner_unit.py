"""Unit tests for hierarchical planner (goal proposing, plan creation, execution)."""

from __future__ import annotations

import pytest

from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.planning.goal import Goal, GoalPriority, GoalStatus
from cogniarch.planning.monitor import PlanMonitor
from cogniarch.planning.plan import Plan, PlanStep
from cogniarch.planning.planner import HierarchicalPlanner


def _make_sensation(**overrides):
    """Helper to create Sensation with defaults."""
    defaults = dict(
        tick=10,
        own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
        own_position=(5, 5),
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
        own_traits={
            "cooperation_tendency": 0.5,
            "curiosity": 0.5,
            "risk_tolerance": 0.5,
            "resource_sharing": 0.5,
            "aggression": 0.5,
            "sociability": 0.5,
        },
    )
    defaults.update(overrides)
    return Sensation(**defaults)


def _make_reflection(**overrides):
    """Helper to create Reflection with defaults."""
    defaults = dict(
        last_action_succeeded=True,
        need_trends={},
        threat_level=0.2,
        opportunity_score=0.5,
        combat_affordance=0.5,
        sharing_affordance=0.5,
        social_affordance=0.5,
        rest_affordance=0.5,
        explore_affordance=0.5,
        urgency_modifier=0.0,
    )
    defaults.update(overrides)
    return Reflection(**defaults)


class TestGoalProposal:
    """Test goal generation based on needs and situation."""

    def test_propose_goals_returns_sorted_by_priority(self):
        """Proposed goals are sorted by priority (lowest value = highest priority)."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 10, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        # Should have survival goal (health<20) and urgent need (hunger<15)
        assert len(goals) >= 2
        # First goal should be highest priority (SURVIVAL or URGENT_NEED)
        assert goals[0].priority.value <= goals[-1].priority.value

    def test_survival_goal_for_critical_health(self):
        """Health < 20 generates SURVIVAL priority goal."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 50, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        survival_goals = [g for g in goals if g.priority == GoalPriority.SURVIVAL]
        assert len(survival_goals) > 0
        assert survival_goals[0].description == "restore_health"

    def test_urgent_need_goal_for_critical_hunger(self):
        """Hunger < 15 generates URGENT_NEED priority goal."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 10, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        urgent_goals = [g for g in goals if g.priority == GoalPriority.URGENT_NEED]
        assert len(urgent_goals) > 0
        assert urgent_goals[0].description == "satisfy_hunger"

    def test_need_goal_for_moderate_need(self):
        """Need < 40 generates NEED priority goal."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 35, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        need_goals = [g for g in goals if g.priority == GoalPriority.NEED]
        assert len(need_goals) > 0
        assert need_goals[0].description == "satisfy_hunger"

    def test_tactical_goal_for_low_inventory(self):
        """Low inventory generates TACTICAL gather goal."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 60},
            own_inventory={"berries": 1},  # Total < 3
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        tactical_goals = [g for g in goals if g.priority == GoalPriority.TACTICAL]
        assert len(tactical_goals) > 0
        assert tactical_goals[0].description == "gather_resources"

    def test_opportunistic_exploration_goal(self):
        """High curiosity + satisfied needs generates OPPORTUNISTIC exploration."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 90, "hunger": 80, "thirst": 80, "energy": 80},
            own_traits={
                "curiosity": 0.8,
                "aggression": 0.5,
                "sociability": 0.5,
                "cooperation_tendency": 0.5,
                "risk_tolerance": 0.5,
                "resource_sharing": 0.5,
            },
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        goals = planner.propose_goals(sensation, reflection, traits)

        opportunistic_goals = [g for g in goals if g.priority == GoalPriority.OPPORTUNISTIC]
        assert len(opportunistic_goals) > 0
        assert opportunistic_goals[0].description == "explore_new_area"


class TestPlanCreation:
    """Test plan generation for different goal types."""

    def test_create_plan_for_hunger_with_berries(self):
        """Plan for hunger when agent has berries: just eat."""
        planner = HierarchicalPlanner("agent_1")
        goal = Goal.create("satisfy_hunger", GoalPriority.NEED, created_tick=10)
        sensation = _make_sensation(own_inventory={"berries": 2})
        reflection = _make_reflection()

        plan = planner.create_plan(goal, sensation, reflection)

        assert len(plan.steps) == 1
        assert plan.steps[0].action_type == "eat"

    def test_create_plan_for_hunger_without_food(self):
        """Plan for hunger without food: move + gather + eat."""
        planner = HierarchicalPlanner("agent_1")
        goal = Goal.create("satisfy_hunger", GoalPriority.NEED, created_tick=10)
        sensation = _make_sensation(own_inventory={})
        reflection = _make_reflection()

        plan = planner.create_plan(goal, sensation, reflection)

        # Should have steps to acquire and consume food
        assert len(plan.steps) >= 1
        action_types = [step.action_type for step in plan.steps]
        assert "eat" in action_types

    def test_create_plan_for_energy(self):
        """Plan for energy: rest."""
        planner = HierarchicalPlanner("agent_1")
        goal = Goal.create("satisfy_energy", GoalPriority.NEED, created_tick=10)
        sensation = _make_sensation()
        reflection = _make_reflection()

        plan = planner.create_plan(goal, sensation, reflection)

        assert len(plan.steps) == 1
        assert plan.steps[0].action_type == "rest"

    def test_create_plan_for_restore_health(self):
        """Plan for restoring health: multiple rest steps."""
        planner = HierarchicalPlanner("agent_1")
        goal = Goal.create("restore_health", GoalPriority.SURVIVAL, created_tick=10)
        sensation = _make_sensation()
        reflection = _make_reflection()

        plan = planner.create_plan(goal, sensation, reflection)

        assert len(plan.steps) == 3
        assert all(step.action_type == "rest" for step in plan.steps)

    def test_create_plan_for_exploration(self):
        """Plan for exploration: series of move steps."""
        planner = HierarchicalPlanner("agent_1")
        goal = Goal.create("explore_new_area", GoalPriority.OPPORTUNISTIC, created_tick=10)
        sensation = _make_sensation()
        reflection = _make_reflection()

        plan = planner.create_plan(goal, sensation, reflection)

        assert len(plan.steps) >= 2
        assert all(step.action_type == "move" for step in plan.steps)


class TestPlanExecution:
    """Test plan execution and step progression."""

    def test_get_next_action_returns_current_step_action(self):
        """get_next_action returns the current step's action type."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 10, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        action_type, plan = planner.get_next_action(sensation, reflection, traits, tick=10)

        assert action_type is not None
        assert isinstance(action_type, str)
        assert plan is not None

    def test_report_success_advances_plan(self):
        """report_action_result(True) advances to next step."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 50, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        # Get first action
        action1, plan1 = planner.get_next_action(sensation, reflection, traits, tick=10)
        initial_index = plan1.current_step_index

        # Report success
        planner.report_action_result(action_succeeded=True, tick=10)

        # Get next action
        action2, plan2 = planner.get_next_action(sensation, reflection, traits, tick=11)

        # Should have advanced
        assert plan2.current_step_index == initial_index + 1

    def test_report_failure_increments_failure_count(self):
        """report_action_result(False) increments goal attempts."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 50, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        # Get action
        planner.get_next_action(sensation, reflection, traits, tick=10)
        goal = planner._goals.get(planner._active_goal_id)
        initial_attempts = goal.attempts

        # Report failure
        planner.report_action_result(action_succeeded=False, tick=10)

        # Attempts should increase
        assert goal.attempts == initial_attempts + 1

    def test_goal_completes_after_all_steps(self):
        """Goal status becomes COMPLETED after all steps succeed."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 80, "hunger": 50, "thirst": 50, "energy": 40}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        # Get action (should be rest for energy)
        action, plan = planner.get_next_action(sensation, reflection, traits, tick=10)
        goal_id = planner._active_goal_id
        goal = planner._goals[goal_id]

        # Execute all steps
        for _ in range(len(plan.steps)):
            planner.report_action_result(action_succeeded=True, tick=10)

        # Goal should be completed
        assert goal.status == GoalStatus.COMPLETED

    def test_goal_fails_after_max_attempts(self):
        """Goal status becomes FAILED after max_attempts failures."""
        planner = HierarchicalPlanner("agent_1")
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 50, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        # Get action
        planner.get_next_action(sensation, reflection, traits, tick=10)
        goal_id = planner._active_goal_id
        goal = planner._goals[goal_id]

        # Set low max_attempts for faster test
        goal.max_attempts = 3

        # Report failures
        for _ in range(3):
            planner.report_action_result(action_succeeded=False, tick=10)

        # Goal should be failed
        assert goal.status == GoalStatus.FAILED


class TestPlanProgress:
    """Test plan progress tracking."""

    def test_plan_progress_starts_at_zero(self):
        """New plan has progress 0.0."""
        plan = Plan(goal_id="test", steps=[PlanStep("rest"), PlanStep("eat")])

        assert plan.progress == 0.0

    def test_plan_progress_advances(self):
        """Plan progress increases as steps complete."""
        plan = Plan(goal_id="test", steps=[PlanStep("rest"), PlanStep("eat")])

        plan.advance()
        assert plan.progress == 0.5

        plan.advance()
        assert plan.progress == 1.0

    def test_plan_progress_empty_plan(self):
        """Empty plan has progress 1.0."""
        plan = Plan(goal_id="test", steps=[])

        assert plan.progress == 1.0


class TestInterruptHandling:
    """Test goal interruption for survival emergencies."""

    def test_interrupt_for_critical_health(self):
        """Critical health interrupts active goal."""
        planner = HierarchicalPlanner("agent_1")

        # Start with exploration goal
        sensation1 = _make_sensation(
            own_needs={"health": 80, "hunger": 80, "thirst": 80, "energy": 80},
            own_traits={
                "curiosity": 0.9,
                "aggression": 0.5,
                "sociability": 0.5,
                "cooperation_tendency": 0.5,
                "risk_tolerance": 0.5,
                "resource_sharing": 0.5,
            },
        )
        reflection1 = _make_reflection()
        traits = sensation1.own_traits
        action1, plan1 = planner.get_next_action(sensation1, reflection1, traits, tick=10)
        planner._goals.get(planner._active_goal_id)

        # Suddenly health drops
        sensation2 = _make_sensation(
            own_needs={"health": 10, "hunger": 80, "thirst": 80, "energy": 80},
            own_traits={
                "curiosity": 0.9,
                "aggression": 0.5,
                "sociability": 0.5,
                "cooperation_tendency": 0.5,
                "risk_tolerance": 0.5,
                "resource_sharing": 0.5,
            },
        )
        action2, plan2 = planner.get_next_action(sensation2, reflection1, traits, tick=11)
        goal2 = planner._goals.get(planner._active_goal_id)

        # Should have switched to restore_health
        assert goal2.description == "restore_health"
        assert goal2.priority == GoalPriority.SURVIVAL

    def test_no_interrupt_if_already_addressing_issue(self):
        """Don't interrupt if already working on the survival goal."""
        planner = HierarchicalPlanner("agent_1")

        # Start with critical health (already on restore_health)
        sensation = _make_sensation(
            own_needs={"health": 15, "hunger": 50, "thirst": 50, "energy": 60}
        )
        reflection = _make_reflection()
        traits = sensation.own_traits

        action1, plan1 = planner.get_next_action(sensation, reflection, traits, tick=10)
        goal1_id = planner._active_goal_id
        planner._goals[goal1_id]

        # Same critical health on next tick
        action2, plan2 = planner.get_next_action(sensation, reflection, traits, tick=11)
        goal2_id = planner._active_goal_id

        # Should be same goal, not a new interrupt
        assert goal2_id == goal1_id


class TestPlanMonitor:
    """Test plan monitoring and metrics."""

    def test_monitor_records_completed_plan(self):
        """PlanMonitor records completed plans."""
        monitor = PlanMonitor()
        goal = Goal.create("satisfy_hunger", GoalPriority.NEED, created_tick=10)
        goal.status = GoalStatus.COMPLETED
        plan = Plan(goal_id=goal.id, steps=[PlanStep("eat")])
        plan.status = "completed"

        monitor.record_plan_outcome(plan, goal)

        assert monitor._completed_goals == 1
        assert len(monitor._plan_history) == 1
        assert monitor._plan_history[0]["goal_status"] == "COMPLETED"

    def test_monitor_records_failed_plan(self):
        """PlanMonitor records failed plans."""
        monitor = PlanMonitor()
        goal = Goal.create("satisfy_hunger", GoalPriority.NEED, created_tick=10)
        goal.status = GoalStatus.FAILED
        plan = Plan(goal_id=goal.id, steps=[PlanStep("eat")])
        plan.status = "failed"

        monitor.record_plan_outcome(plan, goal)

        assert monitor._failed_goals == 1
        assert len(monitor._plan_history) == 1
        assert monitor._plan_history[0]["goal_status"] == "FAILED"

    def test_monitor_planning_stats(self):
        """PlanMonitor computes completion rate correctly."""
        monitor = PlanMonitor()

        # Record 2 completed, 1 failed
        for _ in range(2):
            goal = Goal.create("test", GoalPriority.NEED, created_tick=10)
            goal.status = GoalStatus.COMPLETED
            plan = Plan(goal_id=goal.id, steps=[])
            plan.status = "completed"
            monitor.record_plan_outcome(plan, goal)

        goal = Goal.create("test", GoalPriority.NEED, created_tick=10)
        goal.status = GoalStatus.FAILED
        plan = Plan(goal_id=goal.id, steps=[])
        plan.status = "failed"
        monitor.record_plan_outcome(plan, goal)

        stats = monitor.planning_stats

        assert stats["completed_goals"] == 2
        assert stats["failed_goals"] == 1
        assert stats["completion_rate"] == pytest.approx(2.0 / 3.0)
