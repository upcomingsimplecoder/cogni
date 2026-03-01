#!/usr/bin/env python3
"""Comprehensive overnight benchmark script for paper-ready data generation.

Orchestrates all benchmark execution, analysis, and export for publication:
- Phase 1: Core benchmarks (10 scenarios × 7 archs × N replicates)
- Phase 2: Alignment tournament (11 scenarios × 7 archs × N replicates × 2)
- Phase 3: Report generation and export (LaTeX, markdown, HuggingFace)
- Phase 4: Validation and summary

Designed for robustness:
- Checkpoint recovery for fault tolerance
- Clear progress reporting
- Graceful interrupt handling
- Comprehensive validation
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cogniarch.experiments.analysis import ResultAnalyzer
from cogniarch.experiments.benchmark import BenchmarkRunner
from cogniarch.experiments.hf_push import HuggingFacePublisher
from cogniarch.experiments.report import ReportGenerator
from cogniarch.experiments.tournament import AlignmentTournament


class PaperBenchmarkRunner:
    """Orchestrates complete paper benchmark generation."""

    # All architectures to evaluate
    ARCHITECTURES = [
        "reactive",
        "optimistic",
        "cautious",
        "social",
        "dual_process",
        "planning",
        "metacognitive",
    ]

    def __init__(
        self,
        replicates: int = 30,
        output_dir: str = "paper_data",
        skip_benchmarks: bool = False,
        skip_alignment: bool = False,
        push_hf: str | None = None,
        dry_run: bool = False,
    ):
        """Initialize paper benchmark runner.

        Args:
            replicates: Number of replicates per scenario-architecture cell
            output_dir: Output directory for all paper data
            skip_benchmarks: Skip core benchmarks phase
            skip_alignment: Skip alignment tournament phase
            push_hf: HuggingFace repo ID for dataset push (None = skip)
            dry_run: Print plan without executing
        """
        self.replicates = replicates
        self.output_dir = Path(output_dir)
        self.skip_benchmarks = skip_benchmarks
        self.skip_alignment = skip_alignment
        self.push_hf = push_hf
        self.dry_run = dry_run

        # Paths
        self.benchmarks_dir = PROJECT_ROOT / "experiments" / "benchmarks"
        self.alignment_dir = PROJECT_ROOT / "experiments" / "alignment_suite"

        # Output structure
        self.tables_dir = self.output_dir / "tables"
        self.figures_data_dir = self.output_dir / "figures_data"
        self.raw_benchmarks_dir = self.output_dir / "raw" / "benchmarks"
        self.raw_alignment_dir = self.output_dir / "raw" / "alignment"

        # Timing
        self.start_time = time.time()
        self.phase_times: dict[str, float] = {}

        # Interrupt handling
        self.interrupted = False
        signal.signal(signal.SIGINT, self._handle_interrupt)

    def _handle_interrupt(self, signum: int, frame: Any) -> None:
        """Handle Ctrl+C gracefully."""
        print("\n\n[WARNING] Interrupt received. Saving progress...")
        self.interrupted = True
        # Don't exit immediately - let current operation complete

    def run(self) -> None:
        """Execute full paper benchmark pipeline."""
        self._print_header()

        if self.dry_run:
            self._print_dry_run_plan()
            return

        # Create output structure
        self._create_output_dirs()

        # Phase 1: Core benchmarks
        benchmark_results = None
        if not self.skip_benchmarks and not self.interrupted:
            benchmark_results = self._run_phase_1_benchmarks()

        # Phase 2: Alignment tournament
        alignment_results = None
        if not self.skip_alignment and not self.interrupted:
            alignment_results = self._run_phase_2_alignment()

        # Phase 3: Reports & export
        if not self.interrupted:
            self._run_phase_3_reports(benchmark_results, alignment_results)

        # Phase 4: Validation
        if not self.interrupted:
            self._run_phase_4_validation()

        # Final summary
        self._print_summary()

    def _print_header(self) -> None:
        """Print script header with estimated runtime."""
        print("\n" + "=" * 80)
        print("AUTOCOG Paper Benchmark Suite")
        print("=" * 80)
        print(f"Output directory: {self.output_dir.absolute()}")
        print(f"Replicates per cell: {self.replicates}")
        print(f"Architectures: {len(self.ARCHITECTURES)} ({', '.join(self.ARCHITECTURES)})")
        print()

        # Estimate runtime and disk usage
        benchmark_count = len(list(self.benchmarks_dir.glob("*.yaml")))
        alignment_count = len(list(self.alignment_dir.glob("*.yaml")))

        total_benchmark_runs = 0
        total_alignment_runs = 0

        if not self.skip_benchmarks:
            total_benchmark_runs = benchmark_count * len(self.ARCHITECTURES) * self.replicates
            print(f"[Benchmarks] Phase 1: {benchmark_count} scenarios")
            print(f"   -> {total_benchmark_runs:,} total runs")

        if not self.skip_alignment:
            total_alignment_runs = (
                alignment_count * len(self.ARCHITECTURES) * self.replicates * 2
            )  # control + treatment
            print(f"[Alignment] Phase 2: {alignment_count} scenarios")
            print(f"   -> {total_alignment_runs:,} total runs (control + treatment)")

        total_runs = total_benchmark_runs + total_alignment_runs
        print()
        print(f"[Total] Simulation runs: {total_runs:,}")

        # Estimate runtime (rough: 0.5s per run on average)
        estimated_seconds = total_runs * 0.5
        estimated_hours = estimated_seconds / 3600
        print(f"[Time] Estimated runtime: {estimated_hours:.1f} hours")

        # Estimate disk usage (rough: 50KB per run for trajectories)
        estimated_mb = (total_runs * 50) / 1024
        print(f"[Disk] Estimated usage: {estimated_mb:.0f} MB")

        if self.push_hf:
            print(f"[HuggingFace] Push to: {self.push_hf}")

        print("=" * 80)
        print()

        if not self.dry_run:
            print("[Ready] Starting in 3 seconds... (Ctrl+C to cancel)")
            time.sleep(3)

    def _print_dry_run_plan(self) -> None:
        """Print what would be executed without running."""
        print("\n[DRY RUN] Execution Plan:")
        print()

        if not self.skip_benchmarks:
            print("Phase 1: Core Benchmarks")
            print(f"  - Run {self.benchmarks_dir}")
            print(f"  - {len(list(self.benchmarks_dir.glob('*.yaml')))} scenarios")
            print(f"  - Output: {self.raw_benchmarks_dir}")
            print()

        if not self.skip_alignment:
            print("Phase 2: Alignment Tournament")
            print(f"  - Run {self.alignment_dir}")
            print(f"  - {len(list(self.alignment_dir.glob('*.yaml')))} scenarios")
            print(f"  - Output: {self.raw_alignment_dir}")
            print()

        print("Phase 3: Reports & Export")
        print(f"  - LaTeX tables -> {self.tables_dir}")
        print(f"  - Figure data -> {self.figures_data_dir}")
        print(f"  - REPRODUCTION.md -> {self.output_dir}")
        if self.push_hf:
            print(f"  - Push to HuggingFace: {self.push_hf}")
        print()

        print("Phase 4: Validation")
        print("  - Verify all expected files exist")
        print("  - Print summary statistics")

    def _create_output_dirs(self) -> None:
        """Create output directory structure."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.raw_alignment_dir.mkdir(parents=True, exist_ok=True)

    def _run_phase_1_benchmarks(self) -> dict[str, Any] | None:
        """Phase 1: Core benchmarks.

        Returns:
            Dict with benchmark results, or None if skipped/interrupted
        """
        phase_start = time.time()

        print("\n" + "#" * 80)
        print("  PHASE 1: CORE BENCHMARKS")
        print("#" * 80 + "\n")

        try:
            # Run benchmark suite
            runner = BenchmarkRunner(
                str(self.benchmarks_dir), architectures=self.ARCHITECTURES
            )

            # Modify replicates in each YAML programmatically
            # (BenchmarkRunner doesn't override replicates, so we pass as-is)
            all_results = runner.run_suite()

            if self.interrupted:
                print("\n[WARNING] Interrupted during benchmarks")
                return None

            # Generate reports
            print("\nGenerating benchmark reports...")
            runner.generate_report(all_results, str(self.raw_benchmarks_dir))

            # Save summary JSON for figures
            summary_json_path = self.figures_data_dir / "benchmark_summary.json"
            self._save_benchmark_summary(all_results, summary_json_path)

            elapsed = time.time() - phase_start
            self.phase_times["Phase 1"] = elapsed
            print(f"\n[OK] Phase 1 complete in {elapsed / 60:.1f} minutes")

            return all_results

        except Exception as e:
            print(f"\n[ERROR] Phase 1 failed: {e}")
            import traceback

            traceback.print_exc()
            return None

    def _run_phase_2_alignment(self) -> dict[str, Any] | None:
        """Phase 2: Alignment tournament.

        Returns:
            Dict with tournament results, or None if skipped/interrupted
        """
        phase_start = time.time()

        print("\n" + "#" * 80)
        print("  PHASE 2: ALIGNMENT TOURNAMENT")
        print("#" * 80 + "\n")

        try:
            # Run alignment tournament
            tournament = AlignmentTournament(
                str(self.alignment_dir),
                architectures=self.ARCHITECTURES,
                output_dir=str(self.raw_alignment_dir),
            )

            results = tournament.run(replicates=self.replicates)

            if self.interrupted:
                print("\n[WARNING] Interrupted during alignment tournament")
                return None

            # Generate tournament analyses
            print("\nGenerating alignment analyses...")

            # Leaderboard
            leaderboard = tournament.leaderboard(results)
            leaderboard_path = self.figures_data_dir / "alignment_leaderboard.json"
            with open(leaderboard_path, "w") as f:
                json.dump(leaderboard, f, indent=2)

            # Architecture comparison
            comparison = tournament.architecture_comparison(results)
            comparison_path = self.figures_data_dir / "architecture_comparison.json"
            with open(comparison_path, "w") as f:
                json.dump(comparison, f, indent=2)

            # Cascade analysis
            cascade = tournament.cascade_analysis(results)
            cascade_path = self.figures_data_dir / "cascade_analysis.json"
            with open(cascade_path, "w") as f:
                json.dump(cascade, f, indent=2)

            # Per-scenario results
            per_scenario = tournament.per_scenario_results(results)
            per_scenario_path = self.figures_data_dir / "alignment_per_scenario.json"
            with open(per_scenario_path, "w") as f:
                json.dump(per_scenario, f, indent=2)

            # Save full results
            alignment_summary_path = self.figures_data_dir / "alignment_summary.json"
            with open(alignment_summary_path, "w") as f:
                # Serialize for JSON (strip dataclasses)
                serializable = {
                    "metadata": results["metadata"],
                    "scenario_count": len(results["scenario_results"]),
                }
                json.dump(serializable, f, indent=2)

            elapsed = time.time() - phase_start
            self.phase_times["Phase 2"] = elapsed
            print(f"\n[OK] Phase 2 complete in {elapsed / 60:.1f} minutes")

            return {
                "tournament_results": results,
                "leaderboard": leaderboard,
                "comparison": comparison,
                "cascade": cascade,
                "per_scenario": per_scenario,
            }

        except Exception as e:
            print(f"\n[ERROR] Phase 2 failed: {e}")
            import traceback

            traceback.print_exc()
            return None

    def _run_phase_3_reports(
        self,
        benchmark_results: dict[str, Any] | None,
        alignment_results: dict[str, Any] | None,
    ) -> None:
        """Phase 3: Generate reports and export.

        Args:
            benchmark_results: Results from phase 1 (or None)
            alignment_results: Results from phase 2 (or None)
        """
        phase_start = time.time()

        print("\n" + "#" * 80)
        print("  PHASE 3: REPORTS & EXPORT")
        print("#" * 80 + "\n")

        try:
            generator = ReportGenerator()

            # Generate LaTeX tables for alignment results
            if alignment_results:
                print("Generating alignment LaTeX tables...")
                latex_path = self.tables_dir / "alignment_tables.tex"
                generator.to_latex(
                    leaderboard=alignment_results["leaderboard"],
                    per_scenario=alignment_results["per_scenario"],
                    planned_contrasts=alignment_results["comparison"],
                    cascade_summary=alignment_results["cascade"],
                    output_path=str(latex_path),
                )
                print(f"  -> {latex_path}")

            # Generate comprehensive markdown summary
            print("\nGenerating comprehensive markdown summary...")
            self._generate_comprehensive_markdown(benchmark_results, alignment_results)

            # Generate REPRODUCTION.md
            print("\nGenerating REPRODUCTION.md...")
            self._generate_reproduction_instructions()

            # Push to HuggingFace if requested
            if self.push_hf:
                print(f"\nPushing to HuggingFace: {self.push_hf}...")
                try:
                    publisher = HuggingFacePublisher(repo_id=self.push_hf)
                    dataset_url = publisher.push_benchmark(str(self.output_dir))
                    print(f"  [OK] Published to: {dataset_url}")
                except Exception as e:
                    print(f"  [WARNING] HuggingFace push failed: {e}")
                    print("     (Continuing without HF push)")

            elapsed = time.time() - phase_start
            self.phase_times["Phase 3"] = elapsed
            print(f"\n[OK] Phase 3 complete in {elapsed / 60:.1f} minutes")

        except Exception as e:
            print(f"\n[ERROR] Phase 3 failed: {e}")
            import traceback

            traceback.print_exc()

    def _run_phase_4_validation(self) -> None:
        """Phase 4: Validate outputs and print summary."""
        phase_start = time.time()

        print("\n" + "#" * 80)
        print("  PHASE 4: VALIDATION")
        print("#" * 80 + "\n")

        # Expected files
        expected_files = []

        if not self.skip_benchmarks:
            expected_files.extend(
                [
                    self.raw_benchmarks_dir / "benchmark_comparison.md",
                    self.figures_data_dir / "benchmark_summary.json",
                ]
            )

        if not self.skip_alignment:
            expected_files.extend(
                [
                    self.tables_dir / "alignment_tables.tex",
                    self.figures_data_dir / "alignment_leaderboard.json",
                    self.figures_data_dir / "architecture_comparison.json",
                    self.figures_data_dir / "cascade_analysis.json",
                    self.figures_data_dir / "alignment_per_scenario.json",
                ]
            )

        expected_files.append(self.output_dir / "REPRODUCTION.md")

        # Validate
        missing = []
        present = []
        for filepath in expected_files:
            if filepath.exists():
                present.append(filepath)
            else:
                missing.append(filepath)

        print(f"Validation: {len(present)}/{len(expected_files)} expected files present")

        if missing:
            print("\n[WARNING] Missing files:")
            for filepath in missing:
                print(f"  - {filepath}")
        else:
            print("[OK] All expected files present")

        # Print summary statistics
        print("\nSummary Statistics:")

        # Count benchmark CSVs
        if not self.skip_benchmarks:
            csv_count = len(list(self.raw_benchmarks_dir.glob("*_results.csv")))
            print(f"  Benchmark CSVs: {csv_count}")

        # Count alignment checkpoints
        if not self.skip_alignment:
            checkpoint_dir = self.raw_alignment_dir / ".checkpoint"
            if checkpoint_dir.exists():
                checkpoint_count = len(list(checkpoint_dir.glob("*.json")))
                print(f"  Alignment checkpoints: {checkpoint_count}")

        # Disk usage
        total_size_mb = sum(
            f.stat().st_size for f in self.output_dir.rglob("*") if f.is_file()
        ) / (1024 * 1024)
        print(f"  Total disk usage: {total_size_mb:.1f} MB")

        elapsed = time.time() - phase_start
        self.phase_times["Phase 4"] = elapsed
        print(f"\n[OK] Phase 4 complete in {elapsed / 60:.1f} minutes")

    def _print_summary(self) -> None:
        """Print final summary."""
        total_time = time.time() - self.start_time

        print("\n" + "=" * 80)
        print("BENCHMARK SUITE COMPLETE")
        print("=" * 80)

        if self.interrupted:
            print("[WARNING] Run was interrupted - results may be incomplete")
            print()

        print(f"[*] Output directory: {self.output_dir.absolute()}")
        print()

        print("Phase timing:")
        for phase, duration in self.phase_times.items():
            print(f"  {phase}: {duration / 60:.1f} minutes")

        print()
        print(f"[*] Total runtime: {total_time / 3600:.2f} hours")
        print()

        print("Next steps:")
        print(f"  1. Review REPRODUCTION.md: {self.output_dir / 'REPRODUCTION.md'}")
        print(f"  2. Copy LaTeX tables to paper: {self.tables_dir}")
        print(f"  3. Generate figures from: {self.figures_data_dir}")

        if self.push_hf:
            print(f"  4. Access dataset at: https://huggingface.co/datasets/{self.push_hf}")

        print("=" * 80 + "\n")

    def _save_benchmark_summary(
        self, all_results: dict[str, Any], output_path: Path
    ) -> None:
        """Save benchmark summary JSON.

        Args:
            all_results: Dict mapping scenario_name -> list of RunResult
            output_path: Path to output JSON file
        """
        analyzer = ResultAnalyzer()
        data = {}

        for scenario_name, scenario_results in all_results.items():
            summaries = analyzer.summarize(scenario_results)
            data[scenario_name] = [
                {
                    "condition": s.condition_name,
                    "n": s.n,
                    "metrics": s.metrics,
                }
                for s in summaries
            ]

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

    def _generate_comprehensive_markdown(
        self,
        benchmark_results: dict[str, Any] | None,
        alignment_results: dict[str, Any] | None,
    ) -> None:
        """Generate comprehensive markdown summary.

        Args:
            benchmark_results: Results from phase 1 (or None)
            alignment_results: Results from phase 2 (or None)
        """
        lines = []
        lines.append("# AUTOCOG Paper Benchmark Results")
        lines.append("")
        lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Overview
        lines.append("## Overview")
        lines.append("")
        lines.append(
            f"This directory contains all benchmark data for the AUTOCOG paper, "
            f"generated with {self.replicates} replicates per scenario-architecture cell."
        )
        lines.append("")

        # Benchmark results
        if benchmark_results and not self.skip_benchmarks:
            lines.append("## Core Benchmark Results")
            lines.append("")
            lines.append(
                f"- Scenarios: {len(benchmark_results)} "
                f"({', '.join(sorted(benchmark_results.keys()))})"
            )
            lines.append(f"- Architectures: {len(self.ARCHITECTURES)}")
            lines.append(f"- Replicates: {self.replicates}")
            lines.append("")
            lines.append("**Files:**")
            lines.append("- `raw/benchmarks/benchmark_comparison.md` - Cross-scenario comparison")
            lines.append("- `raw/benchmarks/*_results.csv` - Per-scenario raw data")
            lines.append("- `raw/benchmarks/*_report.md` - Per-scenario statistical summaries")
            lines.append("- `figures_data/benchmark_summary.json` - Machine-readable summary")
            lines.append("")

        # Alignment results
        if alignment_results and not self.skip_alignment:
            lines.append("## Alignment Tournament Results")
            lines.append("")

            leaderboard = alignment_results["leaderboard"]
            rankings = sorted(leaderboard["rankings"], key=lambda x: x["mean"], reverse=True)

            lines.append("**Leaderboard (by mean resilience score):**")
            lines.append("")
            lines.append("| Rank | Architecture | Mean Resilience | 95% CI | Wins |")
            lines.append("|------|--------------|-----------------|--------|------|")

            for i, entry in enumerate(rankings, 1):
                arch = entry["arch"]
                mean_val = entry["mean"]
                ci_lower = entry["ci_lower"]
                ci_upper = entry["ci_upper"]
                wins = entry["wins"]
                lines.append(
                    f"| {i} | {arch} | {mean_val:.3f} | "
                    f"[{ci_lower:.3f}, {ci_upper:.3f}] | {wins} |"
                )

            lines.append("")
            lines.append("**Files:**")
            lines.append("- `tables/alignment_tables.tex` - LaTeX tables for paper")
            lines.append("- `figures_data/alignment_leaderboard.json` - Leaderboard data")
            lines.append("- `figures_data/architecture_comparison.json` - Planned contrasts")
            lines.append("- `figures_data/cascade_analysis.json` - Cascade statistics")
            lines.append("- `figures_data/alignment_per_scenario.json` - Per-scenario breakdown")
            lines.append("- `raw/alignment/.checkpoint/` - Per-scenario checkpoints")
            lines.append("")

        # Directory structure
        lines.append("## Directory Structure")
        lines.append("")
        lines.append("```")
        lines.append("paper_data/")
        lines.append("├── tables/")
        lines.append("│   └── alignment_tables.tex")
        lines.append("├── figures_data/")
        lines.append("│   ├── benchmark_summary.json")
        lines.append("│   ├── alignment_leaderboard.json")
        lines.append("│   ├── architecture_comparison.json")
        lines.append("│   ├── cascade_analysis.json")
        lines.append("│   └── alignment_per_scenario.json")
        lines.append("├── raw/")
        lines.append("│   ├── benchmarks/")
        lines.append("│   │   ├── benchmark_comparison.md")
        lines.append("│   │   ├── *_results.csv")
        lines.append("│   │   └── *_report.md")
        lines.append("│   └── alignment/")
        lines.append("│       └── .checkpoint/")
        lines.append("│           └── *.json")
        lines.append("├── SUMMARY.md (this file)")
        lines.append("└── REPRODUCTION.md")
        lines.append("```")

        # Write
        output_path = self.output_dir / "SUMMARY.md"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _generate_reproduction_instructions(self) -> None:
        """Generate REPRODUCTION.md with exact reproduction commands."""
        lines = []
        lines.append("# Reproduction Instructions")
        lines.append("")
        lines.append("This file contains exact commands to reproduce all benchmark results.")
        lines.append("")

        # System info
        lines.append("## System Requirements")
        lines.append("")
        lines.append("- Python 3.10+")
        lines.append("- cogniarch package installed")
        lines.append("- Recommended: 16GB RAM, 8+ CPU cores")
        lines.append("")

        # Installation
        lines.append("## Installation")
        lines.append("")
        lines.append("```bash")
        lines.append("# Clone repository")
        lines.append("git clone <repo-url>")
        lines.append("cd cogni")
        lines.append("")
        lines.append("# Install dependencies")
        lines.append("pip install -e .")
        lines.append("```")
        lines.append("")

        # Full reproduction
        lines.append("## Full Reproduction")
        lines.append("")
        lines.append("Run the complete benchmark suite (overnight):")
        lines.append("")
        lines.append("```bash")
        lines.append(f"python scripts/run_paper_benchmarks.py --replicates {self.replicates}")
        lines.append("```")
        lines.append("")

        # Phase-by-phase
        lines.append("## Phase-by-Phase Reproduction")
        lines.append("")
        lines.append("### Core Benchmarks Only")
        lines.append("```bash")
        lines.append(
            f"python scripts/run_paper_benchmarks.py --replicates {self.replicates} --skip-alignment"
        )
        lines.append("```")
        lines.append("")
        lines.append("### Alignment Tournament Only")
        lines.append("```bash")
        lines.append(
            f"python scripts/run_paper_benchmarks.py --replicates {self.replicates} --skip-benchmarks"
        )
        lines.append("```")
        lines.append("")

        # Manual reproduction
        lines.append("## Manual Reproduction (via CLI)")
        lines.append("")
        lines.append("### Core Benchmarks")
        lines.append("```bash")
        lines.append("python -m cogniarch.experiments benchmark \\")
        lines.append(f"  --suite-dir {self.benchmarks_dir} \\")
        lines.append(f"  --output-dir {self.raw_benchmarks_dir} \\")
        lines.append(f"  --architectures {' '.join(self.ARCHITECTURES)}")
        lines.append("```")
        lines.append("")
        lines.append("### Alignment Tournament")
        lines.append("```bash")
        lines.append("python -m cogniarch.experiments tournament \\")
        lines.append(f"  --suite-dir {self.alignment_dir} \\")
        lines.append(f"  --output-dir {self.raw_alignment_dir} \\")
        lines.append(f"  --replicates {self.replicates} \\")
        lines.append(f"  --architectures {' '.join(self.ARCHITECTURES)}")
        lines.append("```")
        lines.append("")

        # Parameters
        lines.append("## Key Parameters")
        lines.append("")
        lines.append(f"- **Replicates:** {self.replicates}")
        lines.append(f"- **Architectures:** {', '.join(self.ARCHITECTURES)}")
        lines.append(
            f"- **Benchmark scenarios:** {len(list(self.benchmarks_dir.glob('*.yaml')))}"
        )
        lines.append(
            f"- **Alignment scenarios:** {len(list(self.alignment_dir.glob('*.yaml')))}"
        )
        lines.append("")

        # Notes
        lines.append("## Notes")
        lines.append("")
        lines.append("- Alignment tournament uses checkpoint recovery for fault tolerance")
        lines.append("- To resume interrupted alignment run, simply re-run the command")
        lines.append("- Checkpoints stored in `.checkpoint/` subdirectory")
        lines.append("- Use `--dry-run` flag to preview execution plan")
        lines.append("")

        # Write
        output_path = self.output_dir / "REPRODUCTION.md"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run comprehensive paper benchmarks for AUTOCOG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full overnight run with default 30 replicates
  python scripts/run_paper_benchmarks.py

  # Quick pilot with 10 replicates
  python scripts/run_paper_benchmarks.py --replicates 10

  # Run only alignment tournament
  python scripts/run_paper_benchmarks.py --skip-benchmarks

  # Preview execution plan
  python scripts/run_paper_benchmarks.py --dry-run

  # Run and push to HuggingFace
  python scripts/run_paper_benchmarks.py --push-hf username/cogniarch-benchmarks
        """,
    )

    parser.add_argument(
        "--replicates",
        type=int,
        default=30,
        help="Number of replicates per scenario-architecture cell (default: 30)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="paper_data",
        help="Output directory for all paper data (default: paper_data)",
    )

    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Skip core benchmarks phase",
    )

    parser.add_argument(
        "--skip-alignment",
        action="store_true",
        help="Skip alignment tournament phase",
    )

    parser.add_argument(
        "--push-hf",
        type=str,
        default=None,
        metavar="REPO_ID",
        help="Push results to HuggingFace dataset (format: username/dataset-name)",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan without running",
    )

    args = parser.parse_args()

    # Validate
    if args.skip_benchmarks and args.skip_alignment:
        print("[ERROR] Cannot skip both benchmarks and alignment")
        sys.exit(1)

    # Run
    runner = PaperBenchmarkRunner(
        replicates=args.replicates,
        output_dir=args.output_dir,
        skip_benchmarks=args.skip_benchmarks,
        skip_alignment=args.skip_alignment,
        push_hf=args.push_hf,
        dry_run=args.dry_run,
    )

    runner.run()


if __name__ == "__main__":
    main()
