"""Tests for plugin system integration with main engine and CLI."""

from __future__ import annotations

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.plugins.loader import PluginLoader
from cogniarch.plugins.registry import PluginRegistry
from cogniarch.simulation.engine import SimulationEngine


@pytest.fixture(autouse=True)
def clear_registry():
    """Clear plugin registry before and after each test."""
    PluginRegistry.clear()
    yield
    PluginRegistry.clear()


@pytest.fixture
def temp_plugin_dir(tmp_path):
    """Create temporary plugin directory with sample plugins."""
    plugin_dir = tmp_path / "test_plugins"
    plugin_dir.mkdir()
    return plugin_dir


def test_plugin_loading_from_directory(temp_plugin_dir):
    """Test that PluginLoader.load_all() correctly loads plugins from a directory."""
    # Create a test plugin
    plugin_file = temp_plugin_dir / "test_plugin.py"
    plugin_file.write_text(
        """
from cogniarch.plugins import PluginRegistry

@PluginRegistry.register_metric("test_metric")
def test_metric(engine):
    return 42.0

PluginRegistry.register_archetype(
    name="test_archetype",
    traits={"cooperation": 0.8, "curiosity": 0.6},
    color="purple",
    symbol="T"
)
"""
    )

    # Load plugins
    stats = PluginLoader.load_all([str(temp_plugin_dir)])

    # Verify loading
    assert stats["metrics"] == 1
    assert stats["archetypes"] == 1
    assert PluginRegistry.get_metric("test_metric") is not None
    assert PluginRegistry.get_archetype("test_archetype") is not None


def test_plugin_metrics_called_during_step_all(temp_plugin_dir):
    """Test that plugin-registered metrics are called during engine.step_all()."""
    # Create a plugin that registers a metric
    plugin_file = temp_plugin_dir / "metric_plugin.py"
    plugin_file.write_text(
        """
from cogniarch.plugins import PluginRegistry

call_count = 0

@PluginRegistry.register_metric("agent_count")
def agent_count_metric(engine):
    global call_count
    call_count += 1
    return float(len(engine.agents))
"""
    )

    # Load the plugin
    PluginLoader.load_all([str(temp_plugin_dir)])

    # Create and setup engine
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=3,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Step the engine
    tick_record = engine.step_all()

    # Verify the plugin metric was called
    assert tick_record is not None
    # The metric should be recorded in metrics_collector
    assert hasattr(engine.metrics_collector, "plugin_metrics")
    assert "agent_count" in engine.metrics_collector.plugin_metrics
    assert len(engine.metrics_collector.plugin_metrics["agent_count"]) == 1
    assert engine.metrics_collector.plugin_metrics["agent_count"][0] == 3.0


def test_plugin_metrics_survive_exceptions(temp_plugin_dir):
    """Test that plugin metrics that raise exceptions don't crash the tick loop."""
    # Create a plugin with a failing metric
    plugin_file = temp_plugin_dir / "failing_metric.py"
    plugin_file.write_text(
        """
from cogniarch.plugins import PluginRegistry

@PluginRegistry.register_metric("failing_metric")
def failing_metric(engine):
    raise RuntimeError("Intentional test failure")

@PluginRegistry.register_metric("working_metric")
def working_metric(engine):
    return 100.0
"""
    )

    # Load the plugins
    PluginLoader.load_all([str(temp_plugin_dir)])

    # Create and setup engine
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        seed=42,
        num_agents=2,
    )
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Step should not crash
    tick_record = engine.step_all()

    # Verify working metric was recorded despite the failure
    assert tick_record is not None
    assert "working_metric" in engine.metrics_collector.plugin_metrics
    assert engine.metrics_collector.plugin_metrics["working_metric"][0] == 100.0

    # Failing metric should not have a value recorded (caught exception)
    # It might have an empty list or not be present
    if "failing_metric" in engine.metrics_collector.plugin_metrics:
        assert len(engine.metrics_collector.plugin_metrics["failing_metric"]) == 0


def test_plugin_archetypes_merged_with_builtins():
    """Test that plugin archetypes are merged with built-in archetypes."""
    # Register a custom archetype
    PluginRegistry.register_archetype(
        name="custom_arch",
        traits={"cooperation": 0.9, "aggression": 0.1},
        color="gold",
        symbol="C",
    )

    # Get merged archetypes
    all_archetypes = PluginRegistry.all_archetypes()

    # Verify both built-in and custom archetypes are present
    assert "survivalist" in all_archetypes  # Built-in
    assert "custom_arch" in all_archetypes  # Custom

    # Verify custom archetype data
    custom = all_archetypes["custom_arch"]
    assert custom["traits"]["cooperation"] == 0.9
    assert custom["color"] == "gold"
    assert custom["symbol"] == "C"


def test_plugin_archetype_overrides_builtin():
    """Test that plugin archetypes can override built-in archetypes."""
    # Override a built-in archetype
    PluginRegistry.register_archetype(
        name="survivalist",  # This is a built-in
        traits={"cooperation": 0.99, "curiosity": 0.01},
        color="neon_green",
        symbol="S",
    )

    all_archetypes = PluginRegistry.all_archetypes()

    # Verify override
    survivalist = all_archetypes["survivalist"]
    assert survivalist["traits"]["cooperation"] == 0.99
    assert survivalist["color"] == "neon_green"
