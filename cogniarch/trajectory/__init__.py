"""Trajectory recording and dataset management.

Captures full agent trajectories (personality → decisions → outcomes → trait changes)
for building a proprietary dataset of personality-behavior mappings.
"""

from cogniarch.trajectory.exporter import TrajectoryExporter
from cogniarch.trajectory.loader import TrajectoryLoader
from cogniarch.trajectory.recorder import TrajectoryRecorder
from cogniarch.trajectory.schema import (
    AgentSnapshot,
    EmergenceSnapshot,
    RunMetadata,
    TrajectoryDataset,
)

__all__ = [
    "AgentSnapshot",
    "EmergenceSnapshot",
    "RunMetadata",
    "TrajectoryDataset",
    "TrajectoryRecorder",
    "TrajectoryExporter",
    "TrajectoryLoader",
]

# Optional exports — available only when pyarrow/duckdb are installed
try:
    from cogniarch.trajectory.parquet import ParquetExporter  # noqa: F401

    __all__.append("ParquetExporter")
except ImportError:
    pass

try:
    from cogniarch.trajectory.catalog import RunCatalog  # noqa: F401

    __all__.append("RunCatalog")
except ImportError:
    pass

try:
    from cogniarch.trajectory.query import TrajectoryQuery  # noqa: F401

    __all__.append("TrajectoryQuery")
except ImportError:
    pass
