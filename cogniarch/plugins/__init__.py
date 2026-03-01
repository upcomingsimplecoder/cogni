"""Plugin system for AUTOCOG.

Provides a registry-based plugin architecture for extending:
- Decision strategies
- Actions
- Agent archetypes
- Evaluation strategies
- Metrics
"""

from __future__ import annotations

from cogniarch.plugins.loader import PluginLoader
from cogniarch.plugins.registry import PluginRegistry

__all__ = ["PluginRegistry", "PluginLoader"]
