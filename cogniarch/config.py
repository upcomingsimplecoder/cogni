"""Configuration settings for the cogniarch simulation.

Uses Pydantic Settings for validation and environment variable support.
All settings can be overridden via AUTOCOG_* environment variables.
"""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings


class SimulationConfig(BaseSettings):
    """Global configuration for the survival simulation."""

    # World
    world_width: int = Field(default=32, ge=1, le=1024)
    world_height: int = Field(default=32, ge=1, le=1024)
    seed: int = 42

    # Agent needs decay per tick
    hunger_decay: float = Field(default=0.35, ge=0.0)  # per tick
    thirst_decay: float = Field(default=0.4, ge=0.0)  # per tick (thirst drains faster)
    energy_decay: float = Field(default=0.3, ge=0.0)  # per tick

    # Resource regen
    resource_regen_rate: float = Field(default=0.1, ge=0.0)  # per tick, probability of +1

    # Tick
    ticks_per_day: int = Field(default=24, ge=1)
    max_ticks: int = Field(default=5000, ge=1)

    # Agent vision
    vision_radius: int = Field(default=5, ge=1)

    # Multi-agent
    num_agents: int = Field(default=5, ge=0, le=200)
    agent_archetypes: list[str] = Field(
        default=["gatherer", "explorer", "diplomat", "aggressor", "survivalist"]
    )

    # Cognitive architecture
    default_architecture: str = "reactive"
    agent_architectures: list[str] = Field(default=[])

    # Communication
    communication_range: int = 10
    broadcast_range: int = 6
    message_energy_cost: float = 0.5
    max_messages_per_tick: int = 2

    # Combat
    attack_damage: float = 15.0
    attack_self_damage: float = 2.0
    attack_energy_cost: float = 5.0

    # Trait evolution
    trait_learning_rate: float = 0.01

    # Emergence detection
    cluster_distance_threshold: int = 3
    cluster_sustain_ticks: int = 5
    territory_radius: int = 5
    territory_sustain_ticks: int = 20

    # Emergence awareness (feedback loop)
    emergence_awareness_enabled: bool = True
    emergence_lookback_ticks: int = Field(default=10, ge=1, le=50)
    emergence_memory_enabled: bool = True
    emergence_affordance_weight: float = Field(default=1.0, ge=0.0, le=2.0)

    # LLM strategy
    llm_strategy_enabled: bool = False
    llm_call_interval: int = 5  # call LLM every N ticks

    # LLM models (any OpenAI-compatible endpoint)
    llm_base_url: str = ""  # set via --llm-url or AUTOCOG_LLM_BASE_URL
    llm_api_key: str = Field(default="", exclude=True)  # set via AUTOCOG_LLM_API_KEY
    llm_model: str = "opus"  # primary model name (provider-dependent)
    llm_cheap_model: str = "sonnet"  # fast model name (provider-dependent)
    llm_prompt_version: str = "v2_rich"  # "v1_minimal" | "v2_rich"
    llm_timeout: float = Field(default=30.0, ge=0.0)  # seconds; 0 = no timeout

    # Trajectory recording
    trajectory_recording: bool = False
    trajectory_output_dir: str = "data/trajectories"

    # Checkpointing
    checkpoint_interval: int = 0  # 0 = disabled
    checkpoint_dir: str = "data/checkpoints"
    checkpoint_max: int = 10

    # Server binding
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    live_host: str = "127.0.0.1"
    live_port: int = Field(default=8001, ge=1, le=65535)

    # Theory of Mind
    theory_of_mind_enabled: bool = False

    # Evolution
    evolution_enabled: bool = False
    mutation_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    mutation_magnitude: float = Field(default=0.1, ge=0.0, le=1.0)
    max_population: int = 15
    min_reproduction_age: int = 100
    reproduction_fitness_threshold: float = 0.6
    cultural_transmission_enabled: bool = False
    cultural_observation_range: int = 5  # manhattan distance for behavioral observation
    cultural_adoption_threshold: float = 0.3  # min combined bias score to adopt variant
    cultural_unadoption_threshold: float = 0.15  # unadopt if own success rate below this
    cultural_adoption_cooldown: int = 10  # min ticks between adoption decisions per agent
    cultural_override_probability: float = 0.5  # P(cultural variant overrides personality)
    cultural_snapshot_interval: int = 25  # record cultural state every N ticks

    # Metacognition (Phase 3)
    metacognition_enabled: bool = False
    metacognition_switch_threshold: float = 0.3
    metacognition_switch_patience: int = 5
    metacognition_help_confidence_threshold: float = 0.3
    metacognition_help_stakes_threshold: float = 0.6
    metacognition_deliberation_adjustment_rate: float = 0.05
    metacognition_switch_cooldown: int = 10
    metacognition_fok_enabled: bool = True

    # Emergent Language (Phase 4)
    language_enabled: bool = False
    language_innovation_rate: float = 0.05  # P(agent creates new symbol per tick)
    language_bandwidth_limit: int = 3  # max symbols per message (drives compression)
    language_symbol_energy_cost: float = 0.3  # energy per symbol sent
    language_grounding_reinforcement: float = 0.15  # strength gain on success
    language_grounding_weakening: float = 0.08  # strength loss on failure
    language_decay_rate: float = 0.003  # per-tick decay of unused associations
    language_convention_threshold: float = 0.5  # min strength for convention
    language_convention_min_adopters: int = 3  # min agents to be "established"
    language_communication_range: int = 8  # manhattan distance for symbol messages

    # Coalitions
    coalitions_enabled: bool = False

    # Effectiveness scoring (Track 2)
    effectiveness_scoring_enabled: bool = False
    effectiveness_scoring_interval: int = 50  # ticks between scoring runs
    effectiveness_lookback_window: int = 25  # ticks to look back for outcome measurement
    effectiveness_nudge_history_max: int = 500  # max nudge records to retain

    # Decision threshold learning (Phase 0)
    threshold_learning_enabled: bool = False  # disabled by default until validated
    threshold_base_learning_rate: float = 0.15
    threshold_decay_halflife: float = 30.0
    threshold_min_samples: int = 2
    threshold_lower_bound: float = 0.10
    threshold_upper_bound: float = 0.95

    @model_validator(mode="after")
    def validate_agent_architectures(self):
        if self.agent_architectures and len(self.agent_architectures) != self.num_agents:
            raise ValueError(
                f"agent_architectures length ({len(self.agent_architectures)}) "
                f"must match num_agents ({self.num_agents})"
            )
        return self

    @model_validator(mode="after")
    def validate_effectiveness_coupling(self):
        """Auto-enable effectiveness scoring when threshold learning needs it."""
        if self.threshold_learning_enabled and not self.effectiveness_scoring_enabled:
            self.effectiveness_scoring_enabled = True
        return self

    model_config = {"env_prefix": "AUTOCOG_"}
