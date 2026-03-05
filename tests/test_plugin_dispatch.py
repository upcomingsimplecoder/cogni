"""Tests for plugin dispatch: actions, strategies, archetypes, evaluations."""
from __future__ import annotations

import enum
from unittest.mock import MagicMock

import pytest

from cogniarch.plugins.registry import PluginRegistry
from cogniarch.simulation.actions import (
    Action,
    ActionResult,
    ActionType,
    execute_action,
)


# Create a custom action type for testing plugin dispatch fallback.
# All built-in ActionTypes now have native handlers, so we need
# a truly unknown type to trigger the plugin fallback path.
class _CustomActionType(enum.Enum):
    CUSTOM_PLUGIN_TEST = "custom_plugin_test"


def _make_custom_action(custom_type: _CustomActionType) -> Action:
    """Create an Action with a custom (non-built-in) action type."""
    action = Action(type=ActionType.WAIT)  # placeholder to satisfy __init__
    # Override the type to a custom enum value that won't match any case
    object.__setattr__(action, "type", custom_type) if hasattr(Action, "__dataclass_fields__") else setattr(action, "type", custom_type)
    return action


@pytest.fixture(autouse=True)
def clean_registry():
    """Clear plugin registry before/after each test."""
    PluginRegistry.clear()
    yield
    PluginRegistry.clear()


class TestPluginActionDispatch:
    """Plugin-registered action handlers fire for unknown action types."""

    def test_unknown_action_dispatches_to_plugin(self, agent, world):
        """When match/case falls through, plugin handler is called."""
        call_log = []

        @PluginRegistry.register_action("custom_plugin_test")
        def handle_custom(action, agent, world, registry=None, config=None):
            call_log.append("custom_called")
            return ActionResult(
                action=action, success=True, message="Custom action handled."
            )

        action = _make_custom_action(_CustomActionType.CUSTOM_PLUGIN_TEST)
        result = execute_action(action, agent, world)

        assert result.success is True
        assert result.message == "Custom action handled."
        assert "custom_called" in call_log

    def test_unknown_action_no_plugin_returns_not_implemented(self, agent, world):
        """Without plugin, unknown action returns not-implemented message."""
        action = _make_custom_action(_CustomActionType.CUSTOM_PLUGIN_TEST)
        result = execute_action(action, agent, world)

        assert result.success is False
        assert "not yet implemented" in result.message.lower()

    def test_builtin_actions_not_overridden_by_plugins(self, agent, world):
        """Built-in actions (MOVE, EAT, etc.) still use hardcoded handlers."""
        call_log = []

        @PluginRegistry.register_action("move")
        def fake_move(action, agent, world, registry=None, config=None):
            call_log.append("plugin_move")
            return ActionResult(action=action, success=True, message="Plugin move.")

        from cogniarch.simulation.actions import Direction
        from tests.conftest import find_non_water_pos

        x, y = find_non_water_pos(world)
        agent.x, agent.y = x, y
        action = Action(type=ActionType.MOVE, direction=Direction.EAST)
        result = execute_action(action, agent, world)

        # Built-in handler should have fired, not the plugin
        assert "plugin_move" not in call_log
        assert "Moved" in result.message

    def test_plugin_action_receives_all_args(self, agent, world):
        """Plugin handler receives action, agent, world, registry, config."""
        received = {}

        @PluginRegistry.register_action("custom_plugin_test")
        def handle_custom(action, agent, world, registry=None, config=None):
            received["action"] = action
            received["agent"] = agent
            received["world"] = world
            received["registry"] = registry
            received["config"] = config
            return ActionResult(action=action, success=True, message="Custom.")

        action = _make_custom_action(_CustomActionType.CUSTOM_PLUGIN_TEST)
        execute_action(action, agent, world, registry="fake_reg", config="fake_cfg")

        assert received["action"] is action
        assert received["agent"] is agent
        assert received["world"] is world
        assert received["registry"] == "fake_reg"
        assert received["config"] == "fake_cfg"


class TestPluginArchetypeResolution:
    """Plugin archetypes are resolved by spawn_archetype."""

    def test_spawn_with_plugin_archetype(self):
        """Plugin-registered archetype can be used in spawn_archetype."""
        from cogniarch.agents.archetypes import spawn_archetype
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        PluginRegistry.register_archetype(
            name="medic",
            traits={
                "cooperation_tendency": 0.9,
                "curiosity": 0.3,
                "risk_tolerance": 0.4,
                "resource_sharing": 0.9,
                "aggression": 0.05,
                "sociability": 0.8,
            },
            color="pink",
            symbol="M",
        )

        config = SimulationConfig(world_width=16, world_height=16, seed=42)
        engine = SimulationEngine(config)

        agent = spawn_archetype(
            archetype_name="medic",
            agent_name="medic_0",
            engine=engine,
        )

        assert agent is not None
        assert agent.profile.archetype == "medic"

    def test_builtin_archetype_still_works(self):
        """Built-in archetypes work even when plugins are loaded."""
        from cogniarch.agents.archetypes import spawn_archetype
        from cogniarch.config import SimulationConfig
        from cogniarch.simulation.engine import SimulationEngine

        config = SimulationConfig(world_width=16, world_height=16, seed=42)
        engine = SimulationEngine(config)

        agent = spawn_archetype(
            archetype_name="gatherer",
            agent_name="g_0",
            engine=engine,
        )
        assert agent.profile.archetype == "gatherer"
