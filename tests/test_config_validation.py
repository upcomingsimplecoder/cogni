"""Tests for configuration field validation."""

import pytest
from pydantic import ValidationError

from cogniarch.config import SimulationConfig


class TestWorldValidation:
    def test_rejects_zero_world_width(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_width=0)

    def test_rejects_negative_world_width(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_width=-5)

    def test_rejects_zero_world_height(self):
        with pytest.raises(ValidationError):
            SimulationConfig(world_height=0)

    def test_accepts_valid_world_dimensions(self):
        config = SimulationConfig(world_width=16, world_height=16)
        assert config.world_width == 16


class TestAgentValidation:
    def test_rejects_negative_agents(self):
        with pytest.raises(ValidationError):
            SimulationConfig(num_agents=-1)

    def test_accepts_zero_agents(self):
        """Zero agents is valid — needed for reproduction tests (empty world + add_agent)."""
        config = SimulationConfig(num_agents=0, agent_archetypes=[])
        assert config.num_agents == 0

    def test_accepts_valid_num_agents(self):
        config = SimulationConfig(num_agents=10, agent_archetypes=["survivalist"] * 10)
        assert config.num_agents == 10


class TestDecayRateValidation:
    def test_rejects_negative_hunger_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(hunger_decay=-0.1)

    def test_rejects_negative_thirst_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(thirst_decay=-0.5)

    def test_rejects_negative_energy_decay(self):
        with pytest.raises(ValidationError):
            SimulationConfig(energy_decay=-0.1)


class TestEvolutionValidation:
    def test_rejects_negative_mutation_rate(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_rate=-0.1)

    def test_rejects_mutation_rate_above_one(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_rate=1.5)

    def test_rejects_negative_mutation_magnitude(self):
        with pytest.raises(ValidationError):
            SimulationConfig(mutation_magnitude=-0.1)


class TestResourceValidation:
    def test_rejects_negative_regen_rate(self):
        with pytest.raises(ValidationError):
            SimulationConfig(resource_regen_rate=-0.1)


class TestTickValidation:
    def test_rejects_zero_max_ticks(self):
        with pytest.raises(ValidationError):
            SimulationConfig(max_ticks=0)

    def test_rejects_negative_max_ticks(self):
        with pytest.raises(ValidationError):
            SimulationConfig(max_ticks=-10)


class TestLLMValidation:
    def test_rejects_negative_timeout(self):
        with pytest.raises(ValidationError):
            SimulationConfig(llm_timeout=-5.0)

    def test_accepts_zero_timeout_as_no_timeout(self):
        config = SimulationConfig(llm_timeout=0)
        assert config.llm_timeout == 0

    def test_api_key_excluded_from_dump(self):
        config = SimulationConfig(llm_api_key="secret-key-123")
        dumped = config.model_dump()
        assert "llm_api_key" not in dumped
