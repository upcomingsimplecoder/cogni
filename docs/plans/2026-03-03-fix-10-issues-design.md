# Fix 10 Identified Issues — Design Document

**Date:** 2026-03-03
**Status:** Approved

## P0: Implement 7 Missing Action Handlers (`actions.py`)

| Action | Mechanic | Needs Delta | Preconditions |
|--------|----------|-------------|---------------|
| FLEE | Move 2 tiles away from target_agent_id (double-speed escape) | energy: -3.0 | None |
| FIGHT | Mutual combat: both deal damage, scaled by aggression trait | energy: -8.0, health: -5.0 | Same tile as target |
| SCOUT | Extended vision (2x radius), returns resource/agent info | energy: -2.0 | None |
| CRAFT | Combine 2 wood + 1 stone → "tool" | energy: -3.0 | 2 wood + 1 stone in inventory |
| BUILD_SHELTER | Spend 3 wood, change tile to SHELTER type | energy: -5.0 | 3 wood, tile is GRASS/FOREST |
| LIGHT_FIRE | Spend 1 wood, +2.0 temperature, +5.0 health | energy: -2.0 | 1 wood in inventory |
| STORE | Deposit item onto tile as harvestable cache | energy: -1.0 | Item in inventory |

## P1: ToM Mental Model Checkpoint Persistence

- Add `to_dict()`/`from_dict()` to `AgentModel` and `MindState` (`agent_model.py`)
- Serialize ToM state in `serializer.py:serialize()` — walk strategy chain to find mind_state
- Restore after `rewire_subsystems()` in `serializer.py:deserialize()`

## P1: Trajectory Recorder — Add Effectiveness Data

- Add to `AgentSnapshot`: `effectiveness_nudge_score`, `effectiveness_classifier_accuracy`, `effectiveness_router_quality`
- Add to `AgentSnapshot`: `metacog_fok_confidence` (numeric, not just boolean)
- Extract from `EffectivenessEngine` in `recorder.py:_build_agent_snapshot()`

## P2: Effectiveness Engine — Persist Fitness Snapshots

- Add `fitness_snapshots`, `pending_nudges`, `pending_predictions` to `export_state()`
- Restore in `import_state()` with backward-compatible `.get()` calls

## P2: Wire Plugin Strategy/Evaluation Hooks

- `build_awareness_loop()` → fallback to `PluginRegistry.get_strategy(name)`
- Reflection phase → fallback to `PluginRegistry.get_evaluation(name)`

## P3: Migrate Off `setup_legacy_mode()`

- `main.py` → use `setup_multi_agent()` for all cases
- Test files → replace with `setup_multi_agent(num_agents=1)` pattern via conftest fixture
- Keep `setup_legacy_mode()` for external callers

## P3: Async Event Loop Cleanup (Python 3.14)

- Add `shutdown()` method with task cancellation + await cleanup
- Wrap lifespan context manager for graceful `RuntimeError` handling

## P3: Websockets Legacy API

- Replace `websockets.legacy` usage with `websockets.asyncio.client.connect()`

## P4: Remove Hardcoded p-value

- Implement permutation test (N=100 shuffles) in `alignment_metrics.py`
- Replace `"p_value": 0.05` placeholder with computed value

## P4: Fix Type Ignore Comments (10 of 20)

- `analysis/correlations.py`: Define `AgentDataRecord(TypedDict)`, replace `list[dict]`
- `analysis/phenomena.py`: Define `DeathSpikeRecord(TypedDict)`, replace typed fields
