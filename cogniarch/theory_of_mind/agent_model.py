"""Agent mental models: tracking and predicting other agents' traits, needs, and behavior."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class AgentModel:
    """Mental model of another agent.

    Built from observed behavior over time. Used to predict actions and
    inform strategic decisions.
    """

    agent_id: str
    estimated_traits: dict[str, float] = field(default_factory=dict)
    trait_confidence: dict[str, float] = field(default_factory=dict)
    action_history: deque = field(default_factory=lambda: deque(maxlen=50))
    action_distribution: dict[str, int] = field(default_factory=dict)
    estimated_needs: dict[str, float] = field(default_factory=dict)
    estimated_disposition: float = 0.0  # -1=hostile, 0=neutral, 1=friendly
    predicted_next_action: str | None = None
    prediction_accuracy: float = 0.5  # running accuracy of our predictions
    ticks_observed: int = 0
    last_observed_tick: int = 0
    last_observed_position: tuple[int, int] | None = None
    times_helped_me: int = 0
    times_attacked_me: int = 0
    times_i_helped: int = 0
    times_i_attacked: int = 0

    def __post_init__(self):
        """Initialize default trait estimates."""
        if not self.estimated_traits:
            self.estimated_traits = {
                "cooperation_tendency": 0.5,
                "curiosity": 0.5,
                "risk_tolerance": 0.5,
                "resource_sharing": 0.5,
                "aggression": 0.5,
                "sociability": 0.5,
            }
        if not self.trait_confidence:
            self.trait_confidence = {trait: 0.0 for trait in self.estimated_traits}

    def update_trait(self, trait: str, delta: float, confidence_gain: float = 0.05):
        """Update trait estimate and confidence."""
        if trait in self.estimated_traits:
            old_val = self.estimated_traits[trait]
            new_val = max(0.0, min(1.0, old_val + delta))
            self.estimated_traits[trait] = new_val

            # Confidence increases with observations, capped at 1.0
            current_conf = self.trait_confidence.get(trait, 0.0)
            self.trait_confidence[trait] = min(1.0, current_conf + confidence_gain)

    def record_action(self, action: str):
        """Record observed action to history and distribution."""
        self.action_history.append(action)
        self.action_distribution[action] = self.action_distribution.get(action, 0) + 1

    def get_action_probability(self, action: str) -> float:
        """Get empirical probability of this agent taking given action."""
        total = sum(self.action_distribution.values())
        if total == 0:
            return 0.0
        return self.action_distribution.get(action, 0) / total

    def get_most_common_action(self) -> str | None:
        """Get agent's most frequent action."""
        if not self.action_distribution:
            return None
        return max(self.action_distribution.items(), key=lambda x: x[1])[0]

    def to_dict(self) -> dict:
        """Serialize to dictionary for checkpoint persistence."""
        return {
            "agent_id": self.agent_id,
            "estimated_traits": dict(self.estimated_traits),
            "trait_confidence": dict(self.trait_confidence),
            "action_history": list(self.action_history),
            "action_distribution": dict(self.action_distribution),
            "estimated_needs": dict(self.estimated_needs),
            "estimated_disposition": self.estimated_disposition,
            "predicted_next_action": self.predicted_next_action,
            "prediction_accuracy": self.prediction_accuracy,
            "ticks_observed": self.ticks_observed,
            "last_observed_tick": self.last_observed_tick,
            "last_observed_position": (
                list(self.last_observed_position)
                if self.last_observed_position
                else None
            ),
            "times_helped_me": self.times_helped_me,
            "times_attacked_me": self.times_attacked_me,
            "times_i_helped": self.times_i_helped,
            "times_i_attacked": self.times_i_attacked,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AgentModel:
        """Reconstruct from dictionary."""
        model = cls(agent_id=data["agent_id"])
        model.estimated_traits = dict(data.get("estimated_traits", {}))
        model.trait_confidence = dict(data.get("trait_confidence", {}))
        model.action_history = deque(data.get("action_history", []), maxlen=50)
        model.action_distribution = dict(data.get("action_distribution", {}))
        model.estimated_needs = dict(data.get("estimated_needs", {}))
        model.estimated_disposition = data.get("estimated_disposition", 0.0)
        model.predicted_next_action = data.get("predicted_next_action")
        model.prediction_accuracy = data.get("prediction_accuracy", 0.5)
        model.ticks_observed = data.get("ticks_observed", 0)
        model.last_observed_tick = data.get("last_observed_tick", 0)
        pos = data.get("last_observed_position")
        model.last_observed_position = tuple(pos) if pos else None
        model.times_helped_me = data.get("times_helped_me", 0)
        model.times_attacked_me = data.get("times_attacked_me", 0)
        model.times_i_helped = data.get("times_i_helped", 0)
        model.times_i_attacked = data.get("times_i_attacked", 0)
        return model


@dataclass
class MindState:
    """Collection of all mental models maintained by one agent.

    This is the agent's "theory of mind" state — their understanding
    of other agents in the world.
    """

    owner_id: str
    models: dict[str, AgentModel] = field(default_factory=dict)

    def get_or_create(self, agent_id: str) -> AgentModel:
        """Get existing model or create new one for an agent."""
        if agent_id not in self.models:
            self.models[agent_id] = AgentModel(agent_id=agent_id)
        return self.models[agent_id]

    def get(self, agent_id: str) -> AgentModel | None:
        """Get model if it exists."""
        return self.models.get(agent_id)

    def all_models(self) -> list[AgentModel]:
        """Get all agent models."""
        return list(self.models.values())

    def known_agents(self) -> list[str]:
        """Get all known agent IDs."""
        return list(self.models.keys())

    def export_state(self) -> dict:
        """Export full mind state for checkpoint."""
        return {
            "owner_id": self.owner_id,
            "models": {aid: model.to_dict() for aid, model in self.models.items()},
        }

    def import_state(self, data: dict) -> None:
        """Restore from checkpoint data."""
        self.models = {
            aid: AgentModel.from_dict(model_data)
            for aid, model_data in data.get("models", {}).items()
        }
