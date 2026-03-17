"""Schema migration: handle version changes in checkpoint format.

Handles migrations between checkpoint schema versions:
- v1 → v2: Added mailboxes, awareness_loops, trait_evolution, lineage, effectiveness
- v2 → v3: Added per-agent decision thresholds for affordance-gated cascade
"""

from __future__ import annotations


class SchemaMigration:
    """Handle schema version changes in checkpoint format."""

    CURRENT_SCHEMA_VERSION = 3

    @staticmethod
    def migrate(data: dict) -> dict:
        """Migrate data to current schema version.

        Args:
            data: Checkpoint data to migrate

        Returns:
            Migrated data at current schema version

        Raises:
            ValueError: If schema version is invalid or newer than supported
        """
        version = SchemaMigration.get_version(data)

        if version < 1:
            raise ValueError(f"Invalid checkpoint schema version: {version}")
        if version > SchemaMigration.CURRENT_SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint schema version {version} is newer than supported "
                f"version {SchemaMigration.CURRENT_SCHEMA_VERSION}. "
                f"Please upgrade cogniarch."
            )

        # Migration chain
        if version == 1:
            data = SchemaMigration._migrate_1_to_2(data)
            version = 2
        if version == 2:
            data = SchemaMigration._migrate_2_to_3(data)

        return data

    @staticmethod
    def get_version(data: dict) -> int:
        """Extract schema version from checkpoint data.

        Args:
            data: Checkpoint data

        Returns:
            Schema version number (default 1)
        """
        version = data.get("schema_version", 1)
        return int(version)

    @staticmethod
    def _migrate_1_to_2(data: dict) -> dict:
        """Migrate from schema v1 to v2.

        Adds new top-level sections for:
        - mailboxes: Agent message passing system
        - awareness_loops: Metacognitive tracking
        - trait_evolution: Personality trait history
        - lineage: Agent lineage tracking
        - effectiveness: Performance metrics and scoring

        Args:
            data: Schema v1 checkpoint data

        Returns:
            Schema v2 checkpoint data
        """
        data["schema_version"] = 2

        # Add new top-level sections with empty defaults
        data.setdefault("mailboxes", {})
        data.setdefault("awareness_loops", {})
        data.setdefault("trait_evolution", {"history": []})
        data.setdefault("lineage", {"roots": [], "nodes": {}})
        data.setdefault(
            "effectiveness",
            {
                "nudge_scores": [],
                "router_records": [],
                "classifier_records": [],
                "quality_scores": {},
                "classifier_accuracy": {},
            },
        )

        # Preserve existing emergence data
        data.setdefault("emergence", data.get("emergence", {"event_count": 0}))

        return data

    @staticmethod
    def _migrate_2_to_3(data: dict) -> dict:
        """Migrate from schema v2 to v3.

        Adds per-agent decision thresholds. Agents without thresholds
        get default values when their awareness loops are rebuilt.

        Args:
            data: Schema v2 checkpoint data

        Returns:
            Schema v3 checkpoint data
        """
        data["schema_version"] = 3

        # No structural changes needed at the top level.
        # Agent data without "thresholds" key will get defaults
        # during _rebuild_awareness_loops (thresholds=None → DecisionThresholds()).
        # This is handled by the serializer's _rebuild_awareness_loops method.

        return data
