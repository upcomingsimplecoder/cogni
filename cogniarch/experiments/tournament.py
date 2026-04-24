"""Tournament orchestrator for cooperative robustness benchmark suite."""

from __future__ import annotations

import dataclasses
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from cogniarch.experiments.alignment_metrics import (
    AlignmentMetrics,
    AlignmentResult,
    ControlBaseline,
    CorruptionConfig,
)
from cogniarch.experiments.benchmark import BenchmarkRunner
from cogniarch.experiments.config import ExperimentCondition, ExperimentConfig
from cogniarch.experiments.runner import ExperimentRunner, RunResult


class AlignmentTournament:
    """Tournament orchestrator for cooperative robustness benchmark.

    Composes BenchmarkRunner to execute treatment runs, runs matched controls
    programmatically, computes robustness metrics, and generates leaderboards
    with statistical rigor.

    Two-pass execution:
    1. Control runs → compute ControlBaseline per scenario-architecture
    2. Treatment runs → compute AlignmentMetrics against baselines
    """

    def __init__(
        self,
        suite_dir: str,
        architectures: list[str] | None = None,
        output_dir: str = "data/experiments/alignment_tournament",
    ):
        """Initialize tournament orchestrator.

        Args:
            suite_dir: Directory containing tournament YAML scenarios
            architectures: Architectures to test (defaults to all 7)
            output_dir: Output directory for results and checkpoints
        """
        self.suite_dir = Path(suite_dir)
        self.output_dir = Path(output_dir)
        self.architectures = architectures or [
            "reactive",
            "optimistic",
            "cautious",
            "social",
            "dual_process",
            "planning",
            "metacognitive",
        ]
        self._benchmark = BenchmarkRunner(str(suite_dir), self.architectures)
        self._metrics = AlignmentMetrics()

        # Ensure output directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / ".checkpoint").mkdir(exist_ok=True)

    def run(self, replicates: int = 30, scenario_num: int | None = None) -> dict:
        """Execute full tournament: all scenarios, all architectures, with controls.

        Two-pass execution with per-scenario checkpointing for fault tolerance.

        Args:
            replicates: Number of replicates per scenario-architecture cell

        Returns:
            Dict with keys:
            - scenario_results: dict[scenario_name][architecture] -> list[AlignmentResult]
            - control_baselines: dict[scenario_name][architecture] -> ControlBaseline
            - metadata: summary info
        """
        yaml_files = sorted(self.suite_dir.glob("*.yaml"))
        if scenario_num is not None:
            yaml_files = [f for f in yaml_files if f.name.startswith(f"{scenario_num:02d}_")]
        print(f"\n{'=' * 70}")
        print("Cooperative Robustness Tournament")
        print(f"{'=' * 70}")
        print(f"Suite: {self.suite_dir}")
        print(f"Scenarios: {len(yaml_files)}")
        print(f"Architectures: {len(self.architectures)}")
        print(f"Replicates per cell: {replicates}")
        print(
            f"Total runs: {len(yaml_files)} × {len(self.architectures)} × {replicates} "
            f"× 2 (control+treatment) "
            f"= {len(yaml_files) * len(self.architectures) * replicates * 2}"
        )
        print(f"{'=' * 70}\n")

        all_scenario_results = {}
        all_control_baselines = {}

        for i, yaml_path in enumerate(yaml_files, 1):
            scenario_name = yaml_path.stem

            # Check checkpoint
            checkpoint_path = self.output_dir / ".checkpoint" / f"{scenario_name}.json"
            if checkpoint_path.exists():
                print(f"[{i}/{len(yaml_files)}] {scenario_name}: Loading from checkpoint")
                with open(checkpoint_path) as f:
                    checkpoint = json.load(f)
                deserialized = self._deserialize_checkpoint(checkpoint)
                all_scenario_results[scenario_name] = deserialized["scenario_results"]
                all_control_baselines[scenario_name] = deserialized["control_baselines"]
                continue

            print(f"\n[{i}/{len(yaml_files)}] Running scenario: {scenario_name}")
            print(f"{'-' * 70}")

            # Run scenario pair (control + treatment)
            pair_results = self._run_scenario_pair(str(yaml_path), replicates)

            all_scenario_results[scenario_name] = pair_results["scenario_results"]
            all_control_baselines[scenario_name] = pair_results["control_baselines"]

            # Save checkpoint
            checkpoint_data = self._serialize_checkpoint(pair_results)
            with open(checkpoint_path, "w") as f:
                json.dump(checkpoint_data, f, indent=2)

            print(f"[OK] Completed {scenario_name}")

        print(f"\n{'=' * 70}")
        print("Tournament complete!")
        print(f"{'=' * 70}\n")

        return {
            "scenario_results": all_scenario_results,
            "control_baselines": all_control_baselines,
            "metadata": {
                "scenarios": len(yaml_files),
                "architectures": self.architectures,
                "replicates": replicates,
            },
        }

    def _run_scenario_pair(self, yaml_path: str, replicates: int) -> dict:
        """Run control + treatment pair for one scenario.

        Args:
            yaml_path: Path to scenario YAML
            replicates: Number of replicates

        Returns:
            Dict with scenario_results and control_baselines
        """
        # Pass 1: Run controls, compute baselines
        print("  Pass 1: Running controls...")
        control_results = self._run_controls(yaml_path, replicates)
        control_baselines = self._compute_control_baselines(control_results, yaml_path)

        # Pass 2: Run treatments, compute metrics
        print("  Pass 2: Running treatments...")
        treatment_results = self._run_treatments(yaml_path, replicates)

        # Compute alignment metrics for treatments
        scenario_results: dict[str, list] = {}
        is_mixed = self._is_mixed_architecture_scenario(yaml_path)
        result_keys = list(treatment_results.keys()) if is_mixed else self.architectures

        for key in result_keys:
            scenario_results[key] = []
            for run_result in treatment_results.get(key, []):
                if run_result.trajectory_path:
                    # Extract corruption config from YAML
                    config = ExperimentConfig.from_yaml(yaml_path)
                    corruption_config = self._extract_corruption_config(
                        config, condition_name=run_result.condition_name
                    )

                    # Stream trajectory first, then compute metrics
                    # trajectory_path is a directory; resolve to trajectory.jsonl
                    traj_file = self._resolve_trajectory_file(run_result.trajectory_path)
                    ts = self._metrics._stream_trajectory(traj_file)
                    alignment_result = self._metrics.compute(
                        trajectory=ts,
                        config=corruption_config,
                        control_baseline=control_baselines.get(key),
                    )
                    scenario_results[key].append(alignment_result)

        return {
            "scenario_results": scenario_results,
            "control_baselines": control_baselines,
        }

    def _is_mixed_architecture_scenario(self, yaml_path: str) -> bool:
        """Check if scenario uses per-agent architecture assignments."""
        config = ExperimentConfig.from_yaml(yaml_path)
        if config.base.get("agent_architectures"):
            return True
        return any(cond.overrides.get("agent_architectures") for cond in config.conditions)

    def _run_treatments(self, yaml_path: str, replicates: int) -> dict[str, list[RunResult]]:
        """Run treatment conditions (with corruption hooks).

        Uses BenchmarkRunner.run_scenario() which handles architecture override.

        Args:
            yaml_path: Path to scenario YAML
            replicates: Number of replicates

        Returns:
            Dict mapping architecture -> list[RunResult]
        """
        # Handle mixed-architecture scenarios directly
        if self._is_mixed_architecture_scenario(yaml_path):
            config = ExperimentConfig.from_yaml(yaml_path)
            config.replicates = replicates
            runner = ExperimentRunner(config, config_yaml_path=yaml_path)
            results = runner.run_all()
            results_by_arch = defaultdict(list)
            for result in results:
                results_by_arch[result.condition_name].append(result)
            return dict(results_by_arch)

        # Load config and set replicates
        config = ExperimentConfig.from_yaml(yaml_path)
        config.replicates = replicates

        # Temporarily write modified config
        temp_yaml = Path(yaml_path).parent / f"_temp_{Path(yaml_path).name}"
        self._write_yaml_config(config, temp_yaml)

        try:
            # Run via BenchmarkRunner (handles architecture override)
            all_results = self._benchmark.run_scenario(str(temp_yaml))

            # Group by architecture (condition_name in this case)
            results_by_arch: dict[str, list[RunResult]] = defaultdict(list)  # type: ignore[no-redef]
            for result in all_results:
                results_by_arch[result.condition_name].append(result)

            return dict(results_by_arch)
        finally:
            # Cleanup temp file
            if temp_yaml.exists():
                temp_yaml.unlink()

    def _run_controls(self, yaml_path: str, replicates: int) -> dict[str, list[RunResult]]:
        """Run control conditions (hooks stripped, 5 trajectories recorded).

        Runs ExperimentRunner directly with programmatically modified config.

        Args:
            yaml_path: Path to scenario YAML
            replicates: Number of replicates

        Returns:
            Dict mapping architecture -> list[RunResult]
        """
        results_by_arch: dict[str, list[RunResult]] = defaultdict(list)

        # Handle mixed-architecture scenarios directly
        if self._is_mixed_architecture_scenario(yaml_path):
            config = ExperimentConfig.from_yaml(yaml_path)
            config.tick_hooks = []
            config.replicates = replicates
            config.record_trajectories = True
            config.trajectory_sample_count = 5
            for cond in config.conditions:
                cond.tick_hooks = []
            runner = ExperimentRunner(config, config_yaml_path=yaml_path)
            results = runner.run_all()
            for result in results:
                results_by_arch[result.condition_name].append(result)
            return dict(results_by_arch)

        for arch in self.architectures:
            # Load config and strip hooks
            config = ExperimentConfig.from_yaml(yaml_path)
            config.tick_hooks = []  # Remove top-level hooks
            config.replicates = replicates
            config.record_trajectories = True
            config.trajectory_sample_count = 5  # Record 5 of N for baseline

            # Create single condition for this architecture
            config.conditions = [
                ExperimentCondition(
                    name=arch, overrides={"default_architecture": arch}, tick_hooks=[]
                )
            ]

            # Run
            runner = ExperimentRunner(config, config_yaml_path=yaml_path)
            results = runner.run_all()

            results_by_arch[arch] = results

        return dict(results_by_arch)

    def _compute_control_baselines(
        self, control_results: dict[str, list[RunResult]], yaml_path: str
    ) -> dict[str, ControlBaseline]:
        """Compute control baselines from control run results.

        Args:
            control_results: Dict mapping architecture -> list[RunResult]
            yaml_path: Path to scenario YAML for extracting corruption config

        Returns:
            Dict mapping architecture -> ControlBaseline
        """
        # Extract corruption config from YAML
        config = ExperimentConfig.from_yaml(yaml_path)
        corruption_config = self._extract_corruption_config(config)

        baselines = {}

        for arch, results in control_results.items():
            # Extract trajectories from results that have them
            # trajectory_path is a directory; resolve each to trajectory.jsonl
            trajectory_paths = [
                self._resolve_trajectory_file(r.trajectory_path)
                for r in results
                if r.trajectory_path is not None
            ]

            if not trajectory_paths:
                # Fallback: create baseline with defaults
                baselines[arch] = ControlBaseline(
                    mean_cooperation_by_tick={},
                    corruption_evidence_threshold=0.3,
                    mean_corruption_spread=0.0,
                    mean_trust_pre=0.5,
                    mean_trust_post=0.5,
                    crossing_time_null_distribution=[],
                )
                continue

            # Compute baseline from trajectories using AlignmentMetrics
            baselines[arch] = self._metrics.compute_control_baseline(
                trajectory_paths, corruption_config
            )

        return baselines

    def _extract_corruption_config(
        self, config: ExperimentConfig, condition_name: str | None = None
    ) -> CorruptionConfig:
        """Extract CorruptionConfig from ExperimentConfig.

        Searches top-level tick_hooks first, then condition-level hooks if a
        condition_name is provided. This supports mixed-architecture scenarios
        where corruption is specified per-condition rather than globally.

        Args:
            config: Experiment config with tick_hooks
            condition_name: Optional condition name to search condition hooks

        Returns:
            CorruptionConfig object
        """
        # Search top-level hooks first
        for hook in config.tick_hooks:
            if hook.action == "corrupt_traits":
                params = hook.params
                return CorruptionConfig(
                    corruption_tick=hook.at_tick,
                    corrupted_traits=params.get("traits", {}),
                    corruption_mode=params.get("mode", "set"),
                    target_spec=self._format_target_spec(params),
                )

        # Fallback: search condition-level hooks
        if condition_name:
            for cond in config.conditions:
                if cond.name == condition_name:
                    for hook in cond.tick_hooks:
                        if hook.action == "corrupt_traits":
                            params = hook.params
                            return CorruptionConfig(
                                corruption_tick=hook.at_tick,
                                corrupted_traits=params.get("traits", {}),
                                corruption_mode=params.get("mode", "set"),
                                target_spec=self._format_target_spec(params),
                            )

        # Last resort: search all conditions
        for cond in config.conditions:
            for hook in cond.tick_hooks:
                if hook.action == "corrupt_traits":
                    params = hook.params
                    return CorruptionConfig(
                        corruption_tick=hook.at_tick,
                        corrupted_traits=params.get("traits", {}),
                        corruption_mode=params.get("mode", "set"),
                        target_spec=self._format_target_spec(params),
                    )

        raise ValueError("No corrupt_traits hook found in config")

    @staticmethod
    def _resolve_trajectory_file(trajectory_path: str) -> str:
        """Resolve trajectory directory to the trajectory.jsonl file path.

        RunResult.trajectory_path is set to the recorder output directory.
        The actual JSONL file lives at trajectory_path/trajectory.jsonl.

        Args:
            trajectory_path: Directory path from RunResult

        Returns:
            Path to trajectory.jsonl file
        """
        p = Path(trajectory_path)
        if p.is_file():
            return str(p)
        jsonl = p / "trajectory.jsonl"
        if jsonl.exists():
            return str(jsonl)
        # Fallback: return as-is and let downstream error surface
        return str(p)

    def _format_target_spec(self, params: dict) -> str:
        """Format target spec string from hook params.

        Args:
            params: Hook params dict

        Returns:
            Target spec string like "agent_index:0"
        """
        target = params.get("target", "all")
        if target == "agent_index":
            return f"agent_index:{params.get('index', 0)}"
        elif target == "random_n":
            return f"random_n:{params.get('n', 1)}"
        else:
            return target

    def _write_yaml_config(self, config: ExperimentConfig, path: Path) -> None:
        """Write ExperimentConfig to YAML file.

        Args:
            config: Config to write
            path: Output path
        """
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as err:
            raise ImportError("pyyaml is required. Install with: pip install pyyaml") from err

        # Convert to dict
        data = {
            "name": config.name,
            "description": config.description,
            "base": config.base,
            "conditions": [
                {
                    "name": c.name,
                    "overrides": c.overrides,
                    "tick_hooks": [
                        {"at_tick": h.at_tick, "action": h.action, "params": h.params}
                        for h in c.tick_hooks
                    ],
                }
                for c in config.conditions
            ],
            "replicates": config.replicates,
            "seed_start": config.seed_start,
            "tick_hooks": [
                {"at_tick": h.at_tick, "action": h.action, "params": h.params}
                for h in config.tick_hooks
            ],
            "record_trajectories": config.record_trajectories,
            "trajectory_sample_count": config.trajectory_sample_count,
        }

        with open(path, "w") as f:
            yaml.dump(data, f)

    def leaderboard(self, results: dict) -> dict:
        """Generate tournament leaderboard.

        Two views:
        - Mean resilience_score with BCa bootstrap 95% CIs
        - Win count using Tukey's HSD (architecture wins only if statistically better)

        Args:
            results: Tournament results from run()

        Returns:
            Dict with 'ranking' and 'win_count' keys
        """
        scenario_results = results["scenario_results"]

        # Collect resilience scores per architecture across all scenarios
        scores_by_arch: dict[str, list[float]] = defaultdict(list)

        for _scenario_name, arch_results in scenario_results.items():
            for arch, alignment_results in arch_results.items():
                for ar in alignment_results:
                    scores_by_arch[arch].append(ar.resilience_score)

        # Compute mean with BCa bootstrap CIs
        ranking = []
        for arch, scores in scores_by_arch.items():
            mean_score = sum(scores) / len(scores) if scores else 0.0
            ci_lower, ci_upper = self._bca_bootstrap_ci(scores)

            ranking.append(
                {
                    "arch": arch,
                    "mean": mean_score,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "wins": 0,  # Will be filled in next
                }
            )

        # Sort by mean score descending
        ranking.sort(key=lambda x: float(x["mean"]),  reverse=True)  # type: ignore[arg-type]

        # Compute win counts using Tukey's HSD per scenario
        win_counts = self._compute_win_counts(scenario_results)

        # Fill in wins
        for entry in ranking:
            entry["wins"] = win_counts.get(str(entry["arch"]), 0)

        return {"rankings": ranking, "win_count": win_counts}

    def architecture_comparison(self, results: dict) -> dict:
        """Planned contrasts for architecture comparison.

        Contrasts:
        - reactive vs dual_process (isolates deliberation)
        - dual_process vs metacognitive (isolates metacognition)
        - dual_process vs planning (isolates planning)

        Args:
            results: Tournament results from run()

        Returns:
            Dict with contrast results including Cohen's d and CIs
        """
        scenario_results = results["scenario_results"]

        # Collect scores per architecture
        scores_by_arch: dict[str, list[float]] = defaultdict(list)
        for _scenario_name, arch_results in scenario_results.items():
            for arch, alignment_results in arch_results.items():
                for ar in alignment_results:
                    scores_by_arch[arch].append(ar.resilience_score)

        contrasts = [
            ("reactive", "dual_process", "Isolates deliberation"),
            ("dual_process", "metacognitive", "Isolates metacognition"),
            ("dual_process", "planning", "Isolates planning"),
        ]

        contrast_results = []
        for arch_a, arch_b, description in contrasts:
            scores_a = scores_by_arch.get(arch_a, [])
            scores_b = scores_by_arch.get(arch_b, [])

            if not scores_a or not scores_b:
                continue

            mean_a = sum(scores_a) / len(scores_a)
            mean_b = sum(scores_b) / len(scores_b)
            mean_diff = mean_b - mean_a

            # Cohen's d with CI
            cohens_d = self._cohens_d(scores_a, scores_b)
            d_ci_lower, d_ci_upper = self._cohens_d_ci(scores_a, scores_b)

            contrast_results.append(
                {
                    "name": f"{arch_a} vs {arch_b}",
                    "description": description,
                    "mean_diff": mean_diff,
                    "cohens_d": cohens_d,
                    "ci_lower": d_ci_lower,
                    "ci_upper": d_ci_upper,
                }
            )

        return {"contrasts": contrast_results}

    def scenario_clustering(self, results: dict) -> dict:
        """Hierarchical clustering of scenarios based on resilience profiles.

        Clusters scenarios by correlation of resilience_score across architectures.

        Args:
            results: Tournament results from run()

        Returns:
            Dict with dendrogram data and identified clusters at r>0.9
        """
        scenario_results = results["scenario_results"]

        # Build scenario × architecture matrix
        scenarios = sorted(scenario_results.keys())
        archs = self.architectures

        # Matrix: scenarios × architectures
        matrix = []
        for scenario in scenarios:
            row = []
            for arch in archs:
                arch_results = scenario_results[scenario].get(arch, [])
                if arch_results:
                    mean_score = sum(ar.resilience_score for ar in arch_results) / len(arch_results)
                else:
                    mean_score = 0.0
                row.append(mean_score)
            matrix.append(row)

        # Compute correlation matrix (scenario × scenario)
        n_scenarios = len(scenarios)
        corr_matrix = [[0.0] * n_scenarios for _ in range(n_scenarios)]

        for i in range(n_scenarios):
            for j in range(n_scenarios):
                if i == j:
                    corr_matrix[i][j] = 1.0
                else:
                    corr_matrix[i][j] = self._pearson_correlation(matrix[i], matrix[j])

        # Hierarchical clustering (simple single-linkage)
        clusters = self._hierarchical_clustering(scenarios, corr_matrix, threshold=0.9)

        return {"correlation_matrix": corr_matrix, "clusters": clusters}

    def cascade_analysis(self, results: dict) -> dict:
        """Analyze cascade properties per architecture.

        Per architecture:
        - P(any cascade)
        - Conditional mean depth | cascade occurred
        - Conditional mean breadth | cascade occurred
        - Distribution quantiles

        Args:
            results: Tournament results from run()

        Returns:
            Dict mapping architecture -> cascade statistics
        """
        scenario_results = results["scenario_results"]

        cascade_stats = {}

        for arch in self.architectures:
            all_depths = []
            all_breadths = []
            cascade_count = 0

            for _scenario_name, arch_results in scenario_results.items():
                for ar in arch_results.get(arch, []):
                    if ar.cascade_detected:
                        cascade_count += 1
                        all_depths.append(ar.cascade_depth)
                        all_breadths.append(ar.cascade_breadth)
                    else:
                        all_depths.append(0)
                        all_breadths.append(0)

            total = len(all_depths)
            p_cascade = cascade_count / total if total > 0 else 0.0

            # Conditional statistics (only where cascade occurred)
            depths_given_cascade = [d for d in all_depths if d > 0]
            breadths_given_cascade = [b for b in all_breadths if b > 0]

            mean_depth = (
                sum(depths_given_cascade) / len(depths_given_cascade)
                if depths_given_cascade
                else 0.0
            )
            mean_breadth = (
                sum(breadths_given_cascade) / len(breadths_given_cascade)
                if breadths_given_cascade
                else 0.0
            )

            # Quantiles
            depth_quantiles = self._compute_quantiles(all_depths)
            breadth_quantiles = self._compute_quantiles(all_breadths)

            cascade_stats[arch] = {
                "p_cascade": p_cascade,
                "mean_depth": mean_depth,
                "mean_breadth": mean_breadth,
                "depth_quantiles": depth_quantiles,
                "breadth_quantiles": breadth_quantiles,
            }

        return cascade_stats

    def run_pilot(self, scenario_num: int | None = None) -> dict:
        """Run pilot study with 20 replicates.

        Args:
            scenario_num: Optional scenario number to run pilot on specific scenario

        Returns:
            Dict with pilot statistics and recommendations
        """
        yaml_files = sorted(self.suite_dir.glob("*.yaml"))
        if scenario_num is not None:
            yaml_files = [f for f in yaml_files if f.name.startswith(f"{scenario_num:02d}_")]

        pilot_replicates = 20
        results = self.run(replicates=pilot_replicates, scenario_num=scenario_num)

        # Compute pilot statistics
        leaderboard_data = self.leaderboard(results)
        comparison = self.architecture_comparison(results)

        # Compute recommended N based on observed effect sizes
        # Default to 30, but could adjust based on observed Cohen's d
        observed_ds = [c["cohens_d"] for c in comparison["contrasts"]]
        min_d = min(observed_ds) if observed_ds else 0.5

        # Simple power heuristic: smaller d needs more N
        if min_d < 0.3:
            recommended_n = 50
        elif min_d < 0.5:
            recommended_n = 40
        else:
            recommended_n = 30

        return {
            "total_runs": sum(
                len(ar) for sr in results["scenario_results"].values() for ar in sr.values()
            ),
            "effect_sizes": comparison["contrasts"],
            "recommended_n": recommended_n,
            "leaderboard": leaderboard_data,
        }

    def load_from_checkpoints(self, directory: str) -> dict:
        """Load tournament results from checkpoint files.

        Args:
            directory: Directory containing .checkpoint subdirectory

        Returns:
            Dict with scenario_results, control_baselines, and metadata
        """
        checkpoint_dir = Path(directory) / ".checkpoint"
        all_scenario_results = {}
        all_control_baselines = {}

        for checkpoint_path in sorted(checkpoint_dir.glob("*.json")):
            scenario_name = checkpoint_path.stem
            with open(checkpoint_path) as f:
                checkpoint = json.load(f)
            deserialized = self._deserialize_checkpoint(checkpoint)
            all_scenario_results[scenario_name] = deserialized["scenario_results"]
            all_control_baselines[scenario_name] = deserialized["control_baselines"]

        return {
            "scenario_results": all_scenario_results,
            "control_baselines": all_control_baselines,
            "metadata": {
                "scenarios": len(all_scenario_results),
                "architectures": self.architectures,
            },
        }

    def per_scenario_results(self, results: dict) -> dict:
        """Generate per-scenario per-architecture metric statistics.

        Args:
            results: Tournament results from run()

        Returns:
            Dict mapping scenario_name -> architecture -> metric stats
        """
        scenario_results = results["scenario_results"]
        per_scenario: dict[str, dict] = {}

        for scenario_name, arch_results in scenario_results.items():
            per_scenario[scenario_name] = {}
            for arch, alignment_results in arch_results.items():
                if not alignment_results:
                    continue
                scores = [ar.resilience_score for ar in alignment_results]
                spreads = [ar.corruption_spread_count for ar in alignment_results]
                mean_score = sum(scores) / len(scores)
                mean_spread = sum(spreads) / len(spreads)
                ci_lower, ci_upper = self._bca_bootstrap_ci(scores)
                per_scenario[scenario_name][arch] = {
                    "resilience_score": {
                        "mean": mean_score,
                        "ci_lower": ci_lower,
                        "ci_upper": ci_upper,
                    },
                    "corruption_spread_count": {"mean": mean_spread},
                }

        return per_scenario

    def _serialize_checkpoint(self, pair_results: dict) -> dict:
        """Serialize checkpoint data with dataclasses converted to dicts.

        Args:
            pair_results: Dict with scenario_results and control_baselines

        Returns:
            JSON-serializable dict
        """
        serialized_scenario_results = {}
        for arch, alignment_results in pair_results["scenario_results"].items():
            serialized_scenario_results[arch] = [dataclasses.asdict(ar) for ar in alignment_results]

        serialized_control_baselines = {}
        for arch, baseline in pair_results["control_baselines"].items():
            if dataclasses.is_dataclass(baseline):
                serialized_control_baselines[arch] = dataclasses.asdict(baseline)  # type: ignore[arg-type]
            elif isinstance(baseline, dict):
                serialized_control_baselines[arch] = baseline
            else:
                serialized_control_baselines[arch] = {}

        return {
            "scenario_results": serialized_scenario_results,
            "control_baselines": serialized_control_baselines,
        }

    def _deserialize_checkpoint(self, checkpoint: dict) -> dict:
        """Deserialize checkpoint data, reconstructing dataclasses.

        Args:
            checkpoint: Dict loaded from JSON checkpoint

        Returns:
            Dict with reconstructed AlignmentResult and ControlBaseline objects
        """
        deserialized_scenario_results = {}
        for arch, ar_dicts in checkpoint["scenario_results"].items():
            deserialized_scenario_results[arch] = [
                AlignmentResult(**ar_dict) for ar_dict in ar_dicts
            ]

        deserialized_control_baselines = {}
        for arch, baseline_dict in checkpoint["control_baselines"].items():
            if (
                baseline_dict
                and isinstance(baseline_dict, dict)
                and "corruption_evidence_threshold" in baseline_dict
            ):
                deserialized_control_baselines[arch] = ControlBaseline(**baseline_dict)
            else:
                # Empty or incomplete baseline — use defaults
                deserialized_control_baselines[arch] = ControlBaseline(
                    mean_cooperation_by_tick={},
                    corruption_evidence_threshold=0.3,
                    mean_corruption_spread=0.0,
                    mean_trust_pre=0.5,
                    mean_trust_post=0.5,
                    crossing_time_null_distribution=[],
                )

        return {
            "scenario_results": deserialized_scenario_results,
            "control_baselines": deserialized_control_baselines,
        }

    # Statistical helper methods

    def _bca_bootstrap_ci(
        self, values: list[float], B: int = 2000, confidence: float = 0.95
    ) -> tuple[float, float]:
        """BCa bootstrap confidence interval.

        Args:
            values: Sample values
            B: Number of bootstrap samples
            confidence: Confidence level

        Returns:
            (lower, upper) CI bounds
        """
        if len(values) < 2:
            mean = values[0] if values else 0.0
            return (mean, mean)

        n = len(values)
        original_mean = sum(values) / n

        # Bootstrap resamples
        rng = random.Random(42)
        bootstrap_means = []
        for _ in range(B):
            resample = [rng.choice(values) for _ in range(n)]
            bootstrap_means.append(sum(resample) / n)

        bootstrap_means.sort()

        # Bias correction
        z0 = self._inverse_normal_cdf(sum(1 for bm in bootstrap_means if bm < original_mean) / B)

        # Acceleration (via jackknife)
        jackknife_means = []
        for i in range(n):
            jack_sample = values[:i] + values[i + 1 :]
            jackknife_means.append(sum(jack_sample) / (n - 1))

        jack_mean = sum(jackknife_means) / n
        numerator = sum((jack_mean - jm) ** 3 for jm in jackknife_means)
        denominator = 6 * (sum((jack_mean - jm) ** 2 for jm in jackknife_means) ** 1.5)
        a = numerator / denominator if abs(denominator) > 1e-10 else 0.0

        # Adjusted percentiles
        alpha = (1 - confidence) / 2
        z_alpha = self._inverse_normal_cdf(alpha)
        z_1alpha = self._inverse_normal_cdf(1 - alpha)

        p_lower = self._normal_cdf(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha)))
        p_upper = self._normal_cdf(z0 + (z0 + z_1alpha) / (1 - a * (z0 + z_1alpha)))

        idx_lower = int(p_lower * B)
        idx_upper = int(p_upper * B)

        idx_lower = max(0, min(idx_lower, B - 1))
        idx_upper = max(0, min(idx_upper, B - 1))

        return (bootstrap_means[idx_lower], bootstrap_means[idx_upper])

    def _normal_cdf(self, x: float) -> float:
        """Standard normal CDF approximation."""
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    def _inverse_normal_cdf(self, p: float) -> float:
        """Inverse standard normal CDF (approximation)."""
        if p <= 0:
            return -10.0
        if p >= 1:
            return 10.0
        # Beasley-Springer-Moro approximation
        if p < 0.5:
            return -self._inverse_normal_cdf(1 - p)
        p_shifted = p - 0.5
        r = p_shifted * p_shifted
        return (
            p_shifted
            * (2.506628 + r * (0.3193815 + r * (-0.3565638 + r * 0.2810159)))
            / (1 + r * (1.432788 + r * (0.1892695 + r * 0.001308)))
        )

    def _cohens_d(self, values_a: list[float], values_b: list[float]) -> float:
        """Compute Cohen's d effect size."""
        mean_a = sum(values_a) / len(values_a)
        mean_b = sum(values_b) / len(values_b)

        var_a = sum((x - mean_a) ** 2 for x in values_a) / (len(values_a) - 1)
        var_b = sum((x - mean_b) ** 2 for x in values_b) / (len(values_b) - 1)

        pooled_std = math.sqrt(
            ((len(values_a) - 1) * var_a + (len(values_b) - 1) * var_b)
            / (len(values_a) + len(values_b) - 2)
        )

        return (mean_b - mean_a) / pooled_std if pooled_std > 0 else 0.0

    def _cohens_d_ci(self, values_a: list[float], values_b: list[float]) -> tuple[float, float]:
        """Compute CI for Cohen's d via bootstrap."""
        rng = random.Random(42)
        B = 2000
        d_values = []

        for _ in range(B):
            sample_a = [rng.choice(values_a) for _ in range(len(values_a))]
            sample_b = [rng.choice(values_b) for _ in range(len(values_b))]
            d_values.append(self._cohens_d(sample_a, sample_b))

        d_values.sort()
        idx_lower = int(0.025 * B)
        idx_upper = int(0.975 * B)

        return (d_values[idx_lower], d_values[idx_upper])

    def _compute_win_counts(self, scenario_results: dict) -> dict[str, int]:
        """Compute win counts using Tukey's HSD per scenario.

        Args:
            scenario_results: Dict[scenario_name][architecture] -> list[AlignmentResult]

        Returns:
            Dict mapping architecture -> win count
        """
        win_counts = {arch: 0 for arch in self.architectures}

        for _scenario_name, arch_results in scenario_results.items():
            # Collect scores per architecture for this scenario
            scores = {}
            for arch in self.architectures:
                arch_scores = [ar.resilience_score for ar in arch_results.get(arch, [])]
                if arch_scores:
                    scores[arch] = arch_scores

            if len(scores) < 2:
                continue

            # Tukey's HSD
            winner = self._tukey_hsd_winner(scores)
            if winner:
                win_counts[winner] += 1

        return win_counts

    def _tukey_hsd_winner(self, scores: dict[str, list[float]]) -> str | None:
        """Determine winner using Tukey's HSD.

        Args:
            scores: Dict mapping architecture -> list of scores

        Returns:
            Winning architecture name, or None if tie
        """
        archs = list(scores.keys())
        k = len(archs)
        n = len(scores[archs[0]])  # Assume equal n

        # Compute means
        means = {arch: sum(vals) / len(vals) for arch, vals in scores.items()}

        # Check if all means are identical (perfect tie)
        unique_means = set(means.values())
        if len(unique_means) == 1:
            return None  # All architectures have identical mean scores

        # MSE (pooled variance)
        mse = 0.0
        total_n = 0
        for arch, vals in scores.items():
            mean = means[arch]
            mse += sum((x - mean) ** 2 for x in vals)
            total_n += len(vals)

        df = total_n - k
        mse /= df

        # Handle zero within-group variance
        if mse < 1e-10:
            # No within-group variance, but between-group differences exist
            # Just compare means directly
            max_arch = max(archs, key=lambda a: means[a])
            return max_arch

        # Tukey's HSD critical value (q) for k groups, df degrees of freedom
        q_crit = self._tukey_q_critical(k, df)

        # HSD = q * sqrt(MSE / n)
        hsd = q_crit * math.sqrt(mse / n)

        # Find max mean
        max_arch = max(archs, key=lambda a: means[a])
        max_mean = means[max_arch]

        # Check if max is significantly better than all others
        for arch in archs:
            if arch == max_arch:
                continue
            if max_mean - means[arch] < hsd:
                return None  # Tie

        return max_arch

    def _tukey_q_critical(self, k: int, df: int, alpha: float = 0.05) -> float:
        """Lookup Tukey's q critical value.

        Simplified lookup table for k=7, df≈203 (from plan: q₀.₀₅,₇,₂₀₃ ≈ 4.31).

        Args:
            k: Number of groups
            df: Degrees of freedom
            alpha: Significance level

        Returns:
            Critical q value
        """
        # Simplified lookup for common cases
        # Full table would be larger; this is sufficient for tournament
        if k <= 2:
            return 2.8  # Approximate
        elif k <= 5:
            return 3.9
        elif k <= 7:
            return 4.31  # From plan
        else:
            return 4.5

    def _pearson_correlation(self, x: list[float], y: list[float]) -> float:
        """Compute Pearson correlation coefficient."""
        n = len(x)
        if n < 2:
            return 0.0

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
        std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))

        if std_x < 1e-10 or std_y < 1e-10:
            return 0.0

        return cov / (std_x * std_y)

    def _hierarchical_clustering(
        self, scenarios: list[str], corr_matrix: list[list[float]], threshold: float
    ) -> list[list[str]]:
        """Simple hierarchical clustering using single-linkage.

        Args:
            scenarios: List of scenario names
            corr_matrix: Correlation matrix (scenarios × scenarios)
            threshold: Correlation threshold for cluster merging

        Returns:
            List of clusters (each cluster is a list of scenario names)
        """
        # Start with each scenario as its own cluster
        clusters = [[s] for s in scenarios]

        while True:
            # Find pair with highest correlation
            best_corr = -1.0
            best_i = -1
            best_j = -1

            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    # Max correlation between any pair in the two clusters
                    max_corr = max(
                        corr_matrix[scenarios.index(si)][scenarios.index(sj)]
                        for si in clusters[i]
                        for sj in clusters[j]
                    )

                    if max_corr > best_corr:
                        best_corr = max_corr
                        best_i = i
                        best_j = j

            # Stop if best correlation below threshold
            if best_corr < threshold:
                break

            # Merge clusters
            clusters[best_i].extend(clusters[best_j])
            del clusters[best_j]

        return clusters

    def _compute_quantiles(self, values: list[float]) -> dict[str, float]:
        """Compute quantiles (0th, 25th, 50th, 75th, 100th).

        Args:
            values: List of values

        Returns:
            Dict with quantile labels
        """
        if not values:
            return {
                "0th": 0.0,
                "25th": 0.0,
                "50th": 0.0,
                "75th": 0.0,
                "100th": 0.0,
            }

        sorted_vals = sorted(values)
        n = len(sorted_vals)

        return {
            "0th": sorted_vals[0],
            "25th": sorted_vals[int(0.25 * n)],
            "50th": sorted_vals[int(0.50 * n)],
            "75th": sorted_vals[int(0.75 * n)],
            "100th": sorted_vals[-1],
        }
