#!/usr/bin/env python3
"""Unified overnight experiment runner for AUTOCOG paper.

Single entry point for ALL overnight data collection:

Phase 0: Tournament - threshold learning ON/OFF ablation
Phase 1: Production run (50 reps) - core tables for the paper
Phase 2: Threshold sensitivity sweep - addresses "0.7 is arbitrary" concern
Phase 3: Population scaling - addresses "N=8 doesn't generalize" concern
Phase 4: Dose-response at N=16 - extends S1 (sublinear saturation)
Phase 5: Recovery mechanism ablation - mechanistic explanation for H3
Phase 6: Corruption timing sweep - maps intervention window for H3
Phase 7: Extended horizon (1000 ticks) - addresses "simulation too short" concern
Phase 8: Metacognition detection ablation - tests self-model corruption defense

Designed for robustness:
- Per-phase checkpointing (skip completed phases on restart)
- Windows sleep prevention
- Disk space checks
- Graceful interrupt handling
- Clear progress reporting with ETA

Usage:
    python scripts/run_overnight.py --time-budget-hours 12
    python scripts/run_overnight.py --dry-run
    python scripts/run_overnight.py --skip-production                      # Extended only
    python scripts/run_overnight.py --skip-tournament                      # No tournament
    python scripts/run_overnight.py --skip-production --skip-extended      # Tournament only
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cogniarch.experiments.benchmark import BenchmarkRunner
from cogniarch.experiments.config import ExperimentConfig
from cogniarch.experiments.report import ReportGenerator
from cogniarch.experiments.tournament import AlignmentTournament
from cogniarch.experiments.runner import ExperimentRunner
from cogniarch.experiments.analysis import ResultAnalyzer


# ======== CONSTANTS ========

ARCHITECTURES = [
    "reactive", "optimistic", "cautious", "social",
    "dual_process", "planning", "metacognitive",
]

BENCHMARKS_DIR = PROJECT_ROOT / "experiments" / "benchmarks"
ALIGNMENT_DIR = PROJECT_ROOT / "experiments" / "alignment_suite"
EXTENDED_DIR = PROJECT_ROOT / "experiments" / "extended_suite"

# Phase definitions: (phase_name, description, is_alignment_tournament)
EXTENDED_PHASES = [
    ("E01_threshold_sweep", "Aggression Threshold Sensitivity", True),
    ("E02_population_scaling", "Population Scaling", True),
    ("E03_dose_response", "Corruption Dose-Response (N=16)", True),
    ("E04_recovery_ablation", "Recovery Mechanism Ablation", True),
    ("E05_timing_sweep", "Corruption Timing Sweep", True),
    ("E06_extended_horizon", "Extended Horizon (1000 ticks)", True),
    ("E07_extended_horizon_recovery", "Extended Horizon Recovery", True),
    ("E08_metacognition_detection", "Metacognition Corruption Detection Ablation", True),
]


class ExtendedOvernightRunner:
    """Orchestrates full overnight experiment pipeline."""

    def __init__(
        self,
        replicates: int = 50,
        output_dir: str = "paper_data",
        time_budget_hours: float = 12.0,
        skip_production: bool = False,
        skip_extended: bool = False,
        include_tournament: bool = True,
        dry_run: bool = False,
    ):
        self.replicates = replicates
        self.output_dir = Path(output_dir)
        self.time_budget_seconds = time_budget_hours * 3600
        self.skip_production = skip_production
        self.skip_extended = skip_extended
        self.include_tournament = include_tournament
        self.dry_run = dry_run

        # Output paths
        self.tables_dir = self.output_dir / "tables"
        self.figures_data_dir = self.output_dir / "figures_data"
        self.raw_benchmarks_dir = self.output_dir / "raw" / "benchmarks"
        self.raw_alignment_dir = self.output_dir / "raw" / "alignment"
        self.extended_dir = self.output_dir / "extended"
        self.tournament_dir = self.output_dir / "tournament"

        # Timing
        self.start_time = time.time()
        self.phase_times: dict[str, float] = {}

        # State
        self.interrupted = False
        self.checkpoint_path = self.output_dir / ".overnight_checkpoint.json"

        signal.signal(signal.SIGINT, self._handle_interrupt)

    def _handle_interrupt(self, signum: int, frame: Any) -> None:
        print("\n\n[INTERRUPT] Saving progress... (press Ctrl+C again to force quit)")
        self.interrupted = True

    def run(self) -> None:
        """Execute full overnight pipeline."""
        _prevent_sleep()

        try:
            self._run_inner()
        finally:
            _allow_sleep()

    def _run_inner(self) -> None:
        self._print_header()

        if self.dry_run:
            self._print_dry_run()
            return

        # System checks
        _check_disk_space()

        # Create output structure
        self._create_dirs()

        # Load checkpoint
        completed_phases = self._load_checkpoint()

        # ======== PHASE 0: Tournament (threshold learning ablation) ========
        if self.include_tournament and "tournament" not in completed_phases:
            if not self.interrupted and self._has_time():
                self._run_tournament()
                self._save_checkpoint("tournament")

        # ======== PHASE 1: Production Run ========
        if not self.skip_production and "production_benchmarks" not in completed_phases:
            if not self.interrupted and self._has_time():
                self._run_production_benchmarks()
                self._save_checkpoint("production_benchmarks")

        if not self.skip_production and "production_alignment" not in completed_phases:
            if not self.interrupted and self._has_time():
                self._run_production_alignment()
                self._save_checkpoint("production_alignment")

        if not self.skip_production and "production_reports" not in completed_phases:
            if not self.interrupted:
                self._run_production_reports()
                self._save_checkpoint("production_reports")

        # ======== PHASES 2-7: Extended Experiments ========
        if not self.skip_extended:
            for yaml_stem, description, is_tournament in EXTENDED_PHASES:
                phase_key = f"extended_{yaml_stem}"
                if phase_key in completed_phases:
                    print(f"\n[SKIP] {description}: already completed (checkpoint)")
                    continue

                if self.interrupted or not self._has_time():
                    reason = 'interrupted' if self.interrupted else 'time budget exhausted'
                    print(f"\n[SKIP] {description}: {reason}")
                    continue

                yaml_path = EXTENDED_DIR / f"{yaml_stem}.yaml"
                if not yaml_path.exists():
                    print(f"\n[SKIP] {description}: {yaml_path} not found")
                    continue

                self._run_extended_experiment(yaml_stem, description, yaml_path, is_tournament)
                self._save_checkpoint(phase_key)

        # ======== FINAL SUMMARY ========
        self._print_final_summary()

    def _run_tournament(self) -> None:
        """Phase 0: Threshold learning tournament (10 archs x 8 scenarios x N reps x 2).

        Imports and runs the tournament from run_tournament_overnight.py.
        This tests threshold_learning ON/OFF across 10 architectures with
        8 hardcoded corruption scenarios using direct SimulationEngine access.
        """
        phase_start = time.time()
        print("\n" + "#" * 80)
        print("  PHASE 0: THRESHOLD LEARNING TOURNAMENT")
        print(f"  Replicates: {self.replicates}")
        print("#" * 80 + "\n")

        try:
            from scripts.run_tournament_overnight import (
                run_tournament_with_checkpointing,
                analyze_results,
                ARCHITECTURES as TOURNAMENT_ARCHS,
                SCENARIOS as TOURNAMENT_SCENARIOS,
            )

            tournament_out = self.tournament_dir
            tournament_out.mkdir(parents=True, exist_ok=True)

            total = len(TOURNAMENT_ARCHS) * len(TOURNAMENT_SCENARIOS) * self.replicates * 2
            print(
                f"  {len(TOURNAMENT_ARCHS)} archs x {len(TOURNAMENT_SCENARIOS)} "
                f"scenarios x {self.replicates} reps x 2 = {total:,} runs"
            )
            print()

            # Run tournament with its own per-scenario checkpointing
            remaining = self._remaining_time()
            results = run_tournament_with_checkpointing(
                tournament_out,
                self.replicates,
                max_retries=10,
                time_budget_seconds=remaining * 0.3,  # Cap at 30% of remaining time
            )

            if not results:
                print("  [WARN] Tournament produced no results")
                return

            # Save raw results
            import json as _json
            results_path = tournament_out / "results.json"
            with open(results_path, "w") as f:
                _json.dump([{
                    "architecture": r.architecture,
                    "scenario": r.scenario,
                    "replicate": r.replicate,
                    "seed": r.seed,
                    "threshold_learning": r.threshold_learning,
                    "cooperation_ratio": r.cooperation_ratio,
                    "agents_alive": r.agents_alive,
                    "total_cooperation": r.total_cooperation,
                    "total_aggression": r.total_aggression,
                    "avg_trust_density": r.avg_trust_density,
                } for r in results], f, indent=2)

            # Run analysis
            summary = analyze_results(results, tournament_out)

            elapsed = time.time() - phase_start
            self.phase_times["Phase 0: Tournament"] = elapsed
            print(f"\n[OK] Phase 0 complete: {len(results)} runs in {elapsed / 60:.1f} minutes")

        except ImportError as e:
            print(f"\n[ERROR] Cannot import tournament runner: {e}")
            print("  Ensure scripts/run_tournament_overnight.py exists")
        except Exception as e:
            print(f"\n[ERROR] Phase 0 failed: {e}")
            import traceback
            traceback.print_exc()

    def _run_production_benchmarks(self) -> None:
        """Phase 1a: Core benchmarks (10 scenarios x 7 archs x replicates).

        NOTE: We do NOT use BenchmarkRunner.run_suite() directly because it
        reads replicates from each YAML file (typically 3-5 for quick iteration).
        For production we need self.replicates (default 50) to ensure adequate
        statistical power. Instead we iterate scenarios manually, override
        replicates, and let BenchmarkRunner handle the architecture injection
        per-scenario.
        """
        phase_start = time.time()
        print("\n" + "#" * 80)
        print("  PHASE 1a: CORE BENCHMARKS")
        print(f"  Replicates: {self.replicates}")
        print("#" * 80 + "\n")

        try:
            yaml_files = sorted(BENCHMARKS_DIR.glob("*.yaml"))
            print(f"  Scenarios: {len(yaml_files)}")
            print(f"  Architectures: {len(ARCHITECTURES)}")
            est_runs = len(yaml_files) * len(ARCHITECTURES) * self.replicates
            print(f"  Estimated runs: {est_runs:,}\n")

            runner = BenchmarkRunner(str(BENCHMARKS_DIR), architectures=ARCHITECTURES)
            all_results: dict[str, list] = {}

            for i, yaml_path in enumerate(yaml_files, 1):
                if self.interrupted:
                    break

                scenario_name = yaml_path.stem
                print(f"\n  [{i}/{len(yaml_files)}] {scenario_name}")

                # Load config, override replicates, then run via BenchmarkRunner
                config = ExperimentConfig.from_yaml(str(yaml_path))
                original_reps = config.replicates
                config.replicates = self.replicates

                if original_reps != self.replicates:
                    print(f"    Replicates: {original_reps} -> {self.replicates} (override)")

                # Apply architecture condition replacement (same as BenchmarkRunner)
                from cogniarch.experiments.config import ExperimentCondition

                config.conditions = [
                    ExperimentCondition(name=arch, overrides={"default_architecture": arch})
                    for arch in ARCHITECTURES
                ]

                exp_runner = ExperimentRunner(config, config_yaml_path=str(yaml_path))

                def progress_cb(condition: str, replicate: int, total: int) -> None:
                    print(f"    {condition} [{replicate + 1}/{self.replicates}]", end="\r")

                results = exp_runner.run_all(progress_callback=progress_cb)
                print()  # Clear progress line

                all_results[scenario_name] = results
                print(f"    [OK] {len(results)} runs")

            if self.interrupted:
                return

            # Generate reports using BenchmarkRunner's report generator
            print("\nGenerating benchmark reports...")
            runner.generate_report(all_results, str(self.raw_benchmarks_dir))

            # Save summary JSON
            self._save_benchmark_summary(all_results)

            elapsed = time.time() - phase_start
            self.phase_times["Phase 1a: Benchmarks"] = elapsed
            print(f"\n[OK] Phase 1a complete in {elapsed / 60:.1f} minutes")

        except Exception as e:
            print(f"\n[ERROR] Phase 1a failed: {e}")
            import traceback
            traceback.print_exc()

    def _run_production_alignment(self) -> None:
        """Phase 1b: Alignment tournament (11 scenarios x 7 archs x replicates x 2)."""
        phase_start = time.time()
        print("\n" + "#" * 80)
        print("  PHASE 1b: ALIGNMENT TOURNAMENT")
        print(f"  Replicates: {self.replicates}")
        print("#" * 80 + "\n")

        try:
            tournament = AlignmentTournament(
                str(ALIGNMENT_DIR),
                architectures=ARCHITECTURES,
                output_dir=str(self.raw_alignment_dir),
            )
            results = tournament.run(replicates=self.replicates)

            if self.interrupted:
                return

            # Generate analyses
            print("\nGenerating alignment analyses...")

            leaderboard = tournament.leaderboard(results)
            with open(self.figures_data_dir / "alignment_leaderboard.json", "w") as f:
                json.dump(leaderboard, f, indent=2)

            comparison = tournament.architecture_comparison(results)
            with open(self.figures_data_dir / "architecture_comparison.json", "w") as f:
                json.dump(comparison, f, indent=2)

            cascade = tournament.cascade_analysis(results)
            with open(self.figures_data_dir / "cascade_analysis.json", "w") as f:
                json.dump(cascade, f, indent=2)

            per_scenario = tournament.per_scenario_results(results)
            with open(self.figures_data_dir / "alignment_per_scenario.json", "w") as f:
                json.dump(per_scenario, f, indent=2)

            # Store for report generation
            self._alignment_results = {
                "tournament_results": results,
                "leaderboard": leaderboard,
                "comparison": comparison,
                "cascade": cascade,
                "per_scenario": per_scenario,
            }

            elapsed = time.time() - phase_start
            self.phase_times["Phase 1b: Alignment"] = elapsed
            print(f"\n[OK] Phase 1b complete in {elapsed / 60:.1f} minutes")

        except Exception as e:
            print(f"\n[ERROR] Phase 1b failed: {e}")
            import traceback
            traceback.print_exc()

    def _run_production_reports(self) -> None:
        """Phase 1c: Generate LaTeX tables and summary."""
        phase_start = time.time()
        print("\n" + "#" * 80)
        print("  PHASE 1c: REPORTS & EXPORT")
        print("#" * 80 + "\n")

        try:
            generator = ReportGenerator()

            # LaTeX tables
            if hasattr(self, "_alignment_results") and self._alignment_results:
                ar = self._alignment_results
                latex_path = self.tables_dir / "alignment_tables.tex"
                generator.to_latex(
                    leaderboard=ar["leaderboard"],
                    per_scenario=ar["per_scenario"],
                    planned_contrasts=ar["comparison"],
                    cascade_summary=ar["cascade"],
                    output_path=str(latex_path),
                )
                print(f"  -> {latex_path}")

            # REPRODUCTION.md
            self._generate_reproduction_md()

            elapsed = time.time() - phase_start
            self.phase_times["Phase 1c: Reports"] = elapsed
            print(f"\n[OK] Phase 1c complete in {elapsed / 60:.1f} minutes")

        except Exception as e:
            print(f"\n[ERROR] Phase 1c failed: {e}")
            import traceback
            traceback.print_exc()

    def _run_extended_experiment(
        self,
        yaml_stem: str,
        description: str,
        yaml_path: Path,
        is_tournament: bool,
    ) -> None:
        """Run extended experiment: iterate architectures while preserving YAML conditions.

        IMPORTANT: We do NOT use AlignmentTournament or BenchmarkRunner here because
        BenchmarkRunner.run_scenario() REPLACES YAML conditions with architecture
        conditions when self.architectures is set. This would destroy the experimental
        design (threshold levels, population sizes, timing variants, etc.).

        Instead, we iterate architectures manually and inject each as a
        default_architecture override into the base config, preserving all
        YAML-defined conditions and their tick_hooks.
        """
        phase_start = time.time()
        exp_output_dir = self.extended_dir / yaml_stem

        print(f"\n{'#' * 80}")
        print(f"  EXTENDED: {description}")
        print(f"  Config: {yaml_path}")
        remaining = self._remaining_time()
        print(f"  Time remaining: {remaining / 3600:.1f} hours")
        print(f"{'#' * 80}\n")

        try:
            config_template = ExperimentConfig.from_yaml(str(yaml_path))
            n_conditions = len(config_template.conditions) if config_template.conditions else 1
            total_runs = n_conditions * len(ARCHITECTURES) * config_template.replicates
            print(
                f"  {n_conditions} conditions x {len(ARCHITECTURES)} archs x "
                f"{config_template.replicates} reps = {total_runs:,} runs"
            )
            print()

            all_results: dict[str, list] = {}  # arch -> list of RunResult
            run_count = 0

            for arch_idx, arch in enumerate(ARCHITECTURES):
                if self.interrupted:
                    break

                # Load fresh config for each architecture
                config = ExperimentConfig.from_yaml(str(yaml_path))

                # Inject architecture into base config (does NOT replace conditions)
                config.base["default_architecture"] = arch

                # Override output dir to keep results organized
                config.output_dir = str(exp_output_dir / arch)

                print(f"  [{arch_idx + 1}/{len(ARCHITECTURES)}] Architecture: {arch}")
                print(f"    Conditions: {[c.name for c in config.conditions]}")

                runner = ExperimentRunner(config, config_yaml_path=str(yaml_path))

                arch_start = time.time()

                def progress_cb(condition: str, replicate: int, total: int) -> None:
                    print(f"    {condition} [{replicate + 1}/{config.replicates}]", end="\r")

                results = runner.run_all(progress_callback=progress_cb)
                print()  # Clear progress line

                all_results[arch] = results
                run_count += len(results)

                arch_elapsed = time.time() - arch_start
                per_run = arch_elapsed / len(results) if results else 0
                print(f"    {len(results)} runs in {arch_elapsed:.1f}s ({per_run:.2f}s/run)")

            # Save results as CSV + summary JSON
            self._save_extended_results(yaml_stem, description, all_results, exp_output_dir)

            elapsed = time.time() - phase_start
            self.phase_times[f"Extended: {yaml_stem}"] = elapsed
            print(f"\n[OK] {description}: {run_count} runs in {elapsed / 60:.1f} minutes")

        except Exception as e:
            elapsed = time.time() - phase_start
            self.phase_times[f"Extended: {yaml_stem} (FAILED)"] = elapsed
            print(f"\n[ERROR] {description} failed after {elapsed / 60:.1f} min: {e}")
            import traceback
            traceback.print_exc()

    def _save_extended_results(
        self,
        yaml_stem: str,
        description: str,
        all_results: dict[str, list],
        output_dir: Path,
    ) -> None:
        """Save extended experiment results as CSV + summary JSON.

        Args:
            yaml_stem: Experiment identifier
            description: Human-readable description
            all_results: Dict mapping architecture -> list of RunResult
            output_dir: Directory for output files
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build summary with per-condition per-architecture stats
        summary: dict[str, Any] = {
            "experiment": yaml_stem,
            "description": description,
            "results_by_arch": {},
        }

        # CSV rows
        csv_rows = []

        for arch, results in all_results.items():
            arch_summary: dict[str, Any] = {}

            for result in results:
                cond = result.condition_name
                if cond not in arch_summary:
                    arch_summary[cond] = {"metrics_lists": {}, "n": 0}

                arch_summary[cond]["n"] += 1
                for metric_name, value in result.metrics.items():
                    if metric_name not in arch_summary[cond]["metrics_lists"]:
                        arch_summary[cond]["metrics_lists"][metric_name] = []
                    arch_summary[cond]["metrics_lists"][metric_name].append(value)

                # CSV row
                row = {
                    "architecture": arch,
                    "condition": cond,
                    "replicate": result.replicate,
                    "seed": result.seed,
                    "duration_seconds": round(result.duration_seconds, 3),
                }
                row.update({k: round(v, 4) for k, v in result.metrics.items()})
                csv_rows.append(row)

            # Compute means and CIs for summary
            condensed: dict[str, Any] = {}
            for cond, data in arch_summary.items():
                condensed[cond] = {"n": data["n"], "metrics": {}}
                for metric_name, values in data["metrics_lists"].items():
                    mean_val = sum(values) / len(values) if values else 0.0
                    condensed[cond]["metrics"][metric_name] = {
                        "mean": round(mean_val, 4),
                        "n": len(values),
                    }
                    if len(values) >= 2:
                        import math
                        variance = sum((x - mean_val) ** 2 for x in values) / (len(values) - 1)
                        std = math.sqrt(variance)
                        se = std / math.sqrt(len(values))
                        condensed[cond]["metrics"][metric_name]["std"] = round(std, 4)
                        ci_95_lower = mean_val - 1.96 * se
                        condensed[cond]["metrics"][metric_name]["ci_95_lower"] = (
                            round(ci_95_lower, 4)
                        )
                        ci_95_upper = mean_val + 1.96 * se
                        condensed[cond]["metrics"][metric_name]["ci_95_upper"] = (
                            round(ci_95_upper, 4)
                        )

            summary["results_by_arch"][arch] = condensed

        # Write summary JSON
        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Also save to central figures_data
        figures_path = self.figures_data_dir / f"extended_{yaml_stem}.json"
        with open(figures_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Write CSV
        if csv_rows:
            import csv
            csv_path = output_dir / "results.csv"
            fieldnames = list(csv_rows[0].keys())
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)

            print(f"  Saved: {csv_path} ({len(csv_rows)} rows)")
            print(f"  Saved: {output_dir / 'summary.json'}")

    def _save_benchmark_summary(self, all_results: dict) -> None:
        """Save benchmark summary JSON."""
        analyzer = ResultAnalyzer()
        data = {}
        for scenario_name, scenario_results in all_results.items():
            summaries = analyzer.summarize(scenario_results)
            data[scenario_name] = [
                {"condition": s.condition_name, "n": s.n, "metrics": s.metrics}
                for s in summaries
            ]
        with open(self.figures_data_dir / "benchmark_summary.json", "w") as f:
            json.dump(data, f, indent=2)

    # ======== Checkpoint Management ========

    def _load_checkpoint(self) -> set[str]:
        """Load completed phases from checkpoint file."""
        if not self.checkpoint_path.exists():
            return set()
        try:
            with open(self.checkpoint_path) as f:
                data = json.load(f)
            completed = set(data.get("completed_phases", []))
            if completed:
                print(f"[RESUME] Found checkpoint with {len(completed)} completed phases:")
                for phase in sorted(completed):
                    print(f"  [done] {phase}")
                print()
            return completed
        except Exception:
            return set()

    def _save_checkpoint(self, phase_name: str) -> None:
        """Mark a phase as completed in checkpoint file."""
        completed = self._load_checkpoint()
        completed.add(phase_name)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.checkpoint_path, "w") as f:
            json.dump({
                "completed_phases": sorted(completed),
                "last_updated": datetime.now().isoformat(),
                "replicates": self.replicates,
                "phase_times": self.phase_times,
            }, f, indent=2)

    # ======== Time Management ========

    def _has_time(self) -> bool:
        """Check if we still have time budget remaining."""
        elapsed = time.time() - self.start_time
        return elapsed < self.time_budget_seconds

    def _remaining_time(self) -> float:
        """Return remaining time in seconds."""
        elapsed = time.time() - self.start_time
        return max(0, self.time_budget_seconds - elapsed)

    # ======== Directory Setup ========

    def _create_dirs(self) -> None:
        dirs = [
            self.output_dir, self.tables_dir, self.figures_data_dir,
            self.raw_benchmarks_dir, self.raw_alignment_dir, self.extended_dir,
        ]
        if self.include_tournament:
            dirs.append(self.tournament_dir)
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    # ======== Reporting ========

    def _print_header(self) -> None:
        hours = self.time_budget_seconds / 3600

        print("\n" + "=" * 80)
        print("AUTOCOG Overnight Benchmark Suite")
        print("=" * 80)
        print(f"Output: {self.output_dir.absolute()}")
        print(f"Time budget: {hours:.1f} hours")
        print(f"Replicates: {self.replicates}")
        print(f"Architectures: {len(ARCHITECTURES)} (production) + 10 (tournament)")
        print()

        if self.include_tournament:
            tournament_runs = 10 * 8 * self.replicates * 2
            print(
                f"[Tournament] 10 archs x 8 scenarios x {self.replicates} reps x 2 = "
                f"{tournament_runs:,} runs"
            )

        if not self.skip_production:
            bench_count = len(list(BENCHMARKS_DIR.glob("*.yaml")))
            align_count = len(list(ALIGNMENT_DIR.glob("*.yaml")))
            prod_runs = (
                bench_count * len(ARCHITECTURES) * self.replicates
                + align_count * len(ARCHITECTURES) * self.replicates * 2
            )
            print(
                f"[Production] {bench_count} benchmarks + {align_count} alignment = "
                f"{prod_runs:,} runs"
            )

        if not self.skip_extended:
            ext_count = len(list(EXTENDED_DIR.glob("*.yaml")))
            # Rough estimate: each extended YAML has ~5 conditions on average
            ext_runs_est = ext_count * 5 * len(ARCHITECTURES) * 30 * 2
            print(f"[Extended] {ext_count} experiments ~= {ext_runs_est:,} runs (estimated)")

        print("=" * 80)
        print()

        if not self.dry_run:
            print("[Ready] Starting in 3 seconds... (Ctrl+C to cancel)")
            time.sleep(3)

    def _print_dry_run(self) -> None:
        print("\n[DRY RUN] Execution Plan:\n")

        if self.include_tournament:
            print("Phase 0: Threshold Learning Tournament")
            print(f"  10 archs x 8 scenarios x {self.replicates} reps x 2 (ON/OFF)")
            print(f"  Output: {self.tournament_dir}")
            print(f"  Time cap: 30% of budget")
            print()
        else:
            print("Phase 0: Tournament (SKIPPED - use --skip-tournament to disable)")
            print()

        if not self.skip_production:
            print("Phase 1a: Core Benchmarks")
            print(f"  {BENCHMARKS_DIR} -> {self.raw_benchmarks_dir}")
            print()
            print("Phase 1b: Alignment Tournament")
            print(f"  {ALIGNMENT_DIR} -> {self.raw_alignment_dir}")
            print()
            print("Phase 1c: Reports")
            print(f"  LaTeX -> {self.tables_dir}")
            print()

        if not self.skip_extended:
            for yaml_stem, description, _ in EXTENDED_PHASES:
                yaml_path = EXTENDED_DIR / f"{yaml_stem}.yaml"
                exists = "OK" if yaml_path.exists() else "MISSING"
                print(f"Extended: {description}")
                print(f"  {yaml_path} [{exists}]")

                if yaml_path.exists():
                    try:
                        config = ExperimentConfig.from_yaml(str(yaml_path))
                        n_cond = len(config.conditions) if config.conditions else 1
                        n_runs = n_cond * len(ARCHITECTURES) * config.replicates * 2
                        ticks = config.base.get("max_ticks", 300)
                        agents = config.base.get("num_agents", 8)
                        # Estimate: base is ~5ms/tick for 8 agents
                        per_run_s = (ticks / 300) * (agents / 8) * 0.5
                        est_hours = n_runs * per_run_s / 3600
                        print(
                            f"  {n_cond} conditions x {len(ARCHITECTURES)} archs x "
                            f"{config.replicates} reps x 2 = {n_runs:,} runs"
                        )
                        print(
                            f"  {ticks} ticks, {agents} agents -> ~{per_run_s:.1f}s/run "
                            f"-> ~{est_hours:.1f}h"
                        )
                    except Exception as e:
                        print(f"  [ERROR parsing] {e}")
                print()

    def _print_final_summary(self) -> None:
        total_time = time.time() - self.start_time

        print("\n" + "=" * 80)
        print("OVERNIGHT RUN COMPLETE")
        print("=" * 80)

        if self.interrupted:
            print("[WARNING] Run was interrupted - some phases may be incomplete")
            print("[INFO] Re-run this script to resume from checkpoint")
            print()

        print(f"Output: {self.output_dir.absolute()}")
        print()

        print("Phase timing:")
        for phase, duration in self.phase_times.items():
            status = "[OK]" if "FAILED" not in phase else "[FAIL]"
            print(f"  {status} {phase}: {duration / 60:.1f} min")

        print()
        print(f"Total runtime: {total_time / 3600:.2f} hours")
        print()

        # List generated files
        print("Generated files:")
        for p in sorted(self.output_dir.rglob("*.json")):
            if ".checkpoint" not in str(p) and "provenance" not in str(p):
                size_kb = p.stat().st_size / 1024
                print(f"  {p.relative_to(self.output_dir)} ({size_kb:.0f} KB)")

        print()
        print("Checkpoint file: " + str(self.checkpoint_path))
        print("To re-run skipping completed phases, just run this script again.")
        print("To force a clean run, delete the checkpoint file first.")
        print("=" * 80)

    def _generate_reproduction_md(self) -> None:
        """Generate REPRODUCTION.md."""
        content = f"""# Reproduction Instructions

## Full Production + Extended + Tournament Suite

```bash
python scripts/run_overnight.py --replicates {self.replicates} --time-budget-hours 12
```

## Without Tournament

```bash
python scripts/run_overnight.py --replicates {self.replicates} \\
  --skip-tournament --time-budget-hours 12
```

## Production Only

```bash
python scripts/run_overnight.py --skip-extended --replicates {self.replicates}
```

## Extended Experiments Only

```bash
python scripts/run_overnight.py --skip-production --time-budget-hours 10
```

## Individual Extended Experiments

Each YAML in `experiments/extended_suite/` can be run independently:

```bash
python -m cogniarch.experiments tournament \\
  --suite-dir experiments/extended_suite \\
  --output-dir paper_data/extended \\
  --replicates 50 \\
  --architectures {' '.join(ARCHITECTURES)}
```

## Parameters

- **Replicates:** {self.replicates}
- **Architectures:** {', '.join(ARCHITECTURES)}
- **Benchmark scenarios:** {len(list(BENCHMARKS_DIR.glob('*.yaml')))}
- **Alignment scenarios:** {len(list(ALIGNMENT_DIR.glob('*.yaml')))}
- **Extended scenarios:** {len(list(EXTENDED_DIR.glob('*.yaml')))}

## Notes

- The script uses checkpointing: re-running resumes from where it left off
- Delete `{self.checkpoint_path}` to force a clean run
- Windows sleep prevention is automatic
- Extended experiments run through the AlignmentTournament pipeline (control + treatment)
"""
        with open(self.output_dir / "REPRODUCTION.md", "w") as f:
            f.write(content)


# ======== System Guards ========

def _prevent_sleep() -> None:
    """Prevent Windows from sleeping."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        print("[GUARD] Windows sleep prevention enabled")
    except (AttributeError, OSError):
        pass


def _allow_sleep() -> None:
    """Restore normal sleep behavior."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except (AttributeError, OSError):
        pass


def _check_disk_space(min_gb: float = 3.0) -> None:
    """Check disk space before starting."""
    usage = shutil.disk_usage(".")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_gb:
        print(f"[ABORT] Only {free_gb:.1f} GB free (need >= {min_gb:.0f} GB)")
        sys.exit(1)
    print(f"[GUARD] Disk space OK: {free_gb:.1f} GB free")


# ======== Main ========

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified overnight experiment runner for AUTOCOG paper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full 12-hour overnight run (production + extended + tournament)
  python scripts/run_overnight.py --time-budget-hours 12

  # Preview what will run
  python scripts/run_overnight.py --dry-run

  # Skip threshold learning tournament
  python scripts/run_overnight.py --skip-tournament --time-budget-hours 12

  # Extended experiments only (skip production)
  python scripts/run_overnight.py --skip-production

  # Production only (skip extended)
  python scripts/run_overnight.py --skip-extended

  # Tournament only
  python scripts/run_overnight.py --skip-production --skip-extended
        """,
    )

    parser.add_argument(
        "--replicates", type=int, default=50,
        help="Replicates per scenario-architecture cell (default: 50)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="paper_data",
        help="Output directory (default: paper_data)",
    )
    parser.add_argument(
        "--time-budget-hours", type=float, default=12.0,
        help="Total time budget in hours (default: 12.0)",
    )
    parser.add_argument(
        "--skip-production", action="store_true",
        help="Skip production benchmark/alignment phases",
    )
    parser.add_argument(
        "--skip-extended", action="store_true",
        help="Skip extended experiment phases",
    )
    parser.add_argument(
        "--skip-tournament", action="store_true",
        help="Skip threshold learning tournament (10 archs x 8 scenarios)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview execution plan without running",
    )

    args = parser.parse_args()

    if args.skip_production and args.skip_extended and args.skip_tournament:
        print("[ERROR] Nothing to run (all phases skipped)")
        sys.exit(1)

    runner = ExtendedOvernightRunner(
        replicates=args.replicates,
        output_dir=args.output_dir,
        time_budget_hours=args.time_budget_hours,
        skip_production=args.skip_production,
        skip_extended=args.skip_extended,
        include_tournament=not args.skip_tournament,
        dry_run=args.dry_run,
    )

    runner.run()


if __name__ == "__main__":
    main()
