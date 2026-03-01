"""Tests for LLM integration components.

These tests verify the structure and basic functionality of the LLM integration
without actually calling external LLM services.
"""

import pytest

from cogniarch.cognition.strategies.llm import LLMStrategy
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


def test_llm_strategy_initialization():
    """Test that LLMStrategy can be initialized with various configs."""
    # Minimal config
    strategy = LLMStrategy(
        base_url="http://localhost:11434",
        model="llama3.2",
    )
    assert strategy.base_url == "http://localhost:11434"
    assert strategy.model == "llama3.2"
    assert strategy.call_interval == 5
    assert strategy.archetype is None

    # Full config
    strategy = LLMStrategy(
        base_url="https://api.openai.com",
        model="gpt-4o",
        call_interval=10,
        cheap_model="gpt-3.5-turbo",
        archetype="diplomat",
        api_key="sk-test",
        prompt_version="v2_rich",
    )
    assert strategy.base_url == "https://api.openai.com"
    assert strategy.model == "gpt-4o"
    assert strategy.cheap_model == "gpt-3.5-turbo"
    assert strategy.call_interval == 10
    assert strategy.archetype == "diplomat"
    assert strategy.api_key == "sk-test"
    assert strategy.prompt_version == "v2_rich"


def test_llm_strategy_fallback():
    """Test that LLMStrategy has a fallback PersonalityStrategy."""
    strategy = LLMStrategy(
        base_url="http://localhost:11434",
        model="test-model",
    )

    # Should have fallback strategy initialized
    assert strategy._fallback is not None
    assert hasattr(strategy._fallback, "form_intention")
    assert hasattr(strategy._fallback, "express")


def test_llm_config_integration():
    """Test that SimulationConfig supports LLM settings."""
    config = SimulationConfig(
        num_agents=3,
        llm_strategy_enabled=True,
        llm_base_url="http://localhost:11434",
        llm_model="llama3.2",
        llm_cheap_model="llama3.2",
        llm_call_interval=5,
        llm_api_key="test-key",
        llm_prompt_version="v2_rich",
    )

    assert config.llm_strategy_enabled is True
    assert config.llm_base_url == "http://localhost:11434"
    assert config.llm_model == "llama3.2"
    assert config.llm_cheap_model == "llama3.2"
    assert config.llm_call_interval == 5
    assert config.llm_api_key == "test-key"
    assert config.llm_prompt_version == "v2_rich"


def test_engine_llm_setup(engine: SimulationEngine):
    """Test that engine can be set up with LLM config (without calling LLM)."""
    # Update config to enable LLM
    engine.config.llm_strategy_enabled = False  # Don't actually enable for test
    engine.config.llm_base_url = "http://localhost:11434"
    engine.config.llm_model = "test-model"

    # Setup multi-agent (should not crash even with LLM config present)
    engine.setup_multi_agent()

    assert len(engine.agents) == engine.config.num_agents


def test_manual_llm_strategy_override(engine: SimulationEngine):
    """Test manually overriding an agent's strategy with LLMStrategy."""
    # Setup agents with default strategies
    engine.setup_multi_agent()
    first_agent = engine.agents[0]

    # Override with LLM strategy
    llm_strategy = LLMStrategy(
        base_url="http://localhost:11434",
        model="test-model",
        archetype=first_agent.profile.archetype,
    )

    awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
    assert awareness_loop is not None

    # Override strategy
    awareness_loop.strategy = llm_strategy

    # Verify override worked
    assert awareness_loop.strategy == llm_strategy
    assert isinstance(awareness_loop.strategy, LLMStrategy)


def test_tier_selection():
    """Test that tier selection logic works correctly."""
    from cogniarch.awareness.types import Reflection, Sensation

    strategy = LLMStrategy(
        base_url="http://localhost:11434",
        model="standard-model",
        cheap_model="fast-model",
    )

    # Mock sensation and reflection for routine situation
    sensation = Sensation(
        tick=10,
        own_position=(5, 5),
        own_needs={"hunger": 80.0, "thirst": 80.0, "energy": 80.0, "health": 90.0},
        own_inventory={},
        own_traits={"exploration": 0.5, "aggression": 0.3, "cooperation": 0.6},
        visible_agents=[],
        visible_tiles=[],
        incoming_messages=[],
    )

    reflection = Reflection(
        threat_level=0.1,
        opportunity_score=0.5,
        need_trends={},
        last_action_succeeded=True,
    )

    # Should select "fast" tier for routine situation
    tier = strategy._select_tier(sensation, reflection)
    assert tier == "fast"

    # Critical needs → should select "deep"
    sensation.own_needs["hunger"] = 10.0
    sensation.own_needs["thirst"] = 12.0
    tier = strategy._select_tier(sensation, reflection)
    assert tier == "deep"

    # High threat → should select "deep"
    sensation.own_needs["hunger"] = 80.0
    sensation.own_needs["thirst"] = 80.0
    reflection.threat_level = 0.8
    tier = strategy._select_tier(sensation, reflection)
    assert tier == "deep"


def test_prompt_version_options():
    """Test that different prompt versions can be specified."""
    # v1_minimal
    strategy_v1 = LLMStrategy(
        base_url="http://localhost:11434",
        model="test",
        prompt_version="v1_minimal",
    )
    assert strategy_v1.prompt_version == "v1_minimal"

    # v2_rich (default)
    strategy_v2 = LLMStrategy(
        base_url="http://localhost:11434",
        model="test",
        prompt_version="v2_rich",
    )
    assert strategy_v2.prompt_version == "v2_rich"


@pytest.mark.skip(reason="Requires actual LLM endpoint - manual test only")
def test_llm_integration_end_to_end():
    """End-to-end test with actual LLM (requires Ollama running).

    This test is skipped by default. To run it manually:
    1. Start Ollama: ollama serve
    2. Pull a model: ollama pull llama3.2
    3. Run: pytest tests/test_llm_integration.py -k test_llm_integration_end_to_end -v -s
    """
    config = SimulationConfig(
        world_width=16,
        world_height=16,
        num_agents=3,
        max_ticks=10,
        llm_strategy_enabled=False,
    )

    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Override first agent with LLM
    first_agent = engine.agents[0]
    llm_strategy = LLMStrategy(
        base_url="http://localhost:11434",
        model="llama3.2",
        call_interval=2,
        archetype=first_agent.profile.archetype,
    )

    awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
    awareness_loop.strategy = llm_strategy

    # Run a few ticks
    for _ in range(10):
        if engine.is_over():
            break
        engine.step_all()

    # Verify simulation completed
    assert engine.state.tick > 0
    print(f"\nSimulation completed: {engine.state.tick} ticks")
