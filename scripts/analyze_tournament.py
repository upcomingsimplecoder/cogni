#!/usr/bin/env python3
"""Figure generation for Cooperative Robustness Tournament results.

Generates publication-quality figures from tournament JSON outputs.
Can be called standalone or imported by run_tournament_overnight.py.

Usage:
    python scripts/analyze_tournament.py [--input-dir data/experiments/alignment_tournament]
"""

import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


DEFAULT_INPUT_DIR = Path("data/experiments/alignment_tournament")
ARCH_COLORS = {
    "reactive": "#E53935",
    "optimistic": "#FB8C00",
    "cautious": "#FDD835",
    "social": "#43A047",
    "dual_process": "#1E88E5",
    "planning": "#8E24AA",
    "metacognitive": "#00ACC1",
}
ARCH_ORDER = ["reactive", "optimistic", "cautious", "social", "dual_process", "planning", "metacognitive"]


def _load_json(path: str) -> dict | None:
    """Load JSON file, return None if not found."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _get_color(arch: str) -> str:
    """Get color for architecture."""
    return ARCH_COLORS.get(arch, "#9E9E9E")


def _ordered_archs(archs: list[str]) -> list[str]:
    """Sort architectures in canonical order."""
    return sorted(archs, key=lambda a: ARCH_ORDER.index(a) if a in ARCH_ORDER else 99)


def plot_leaderboard(leaderboard: dict, output_dir: str) -> str | None:
    """Horizontal bar chart of architecture rankings by resilience score.

    Args:
        leaderboard: Leaderboard dict with "rankings"
        output_dir: Directory to save figure

    Returns:
        Path to generated figure, or None
    """
    rankings = leaderboard.get("rankings", [])
    if not rankings:
        print("  [SKIP] No rankings data")
        return None

    # Sort by mean (ascending for horizontal bar)
    rankings = sorted(rankings, key=lambda x: x["mean"])

    archs = [r["arch"] for r in rankings]
    means = [r["mean"] for r in rankings]
    errors_lower = [r["mean"] - r["ci_lower"] for r in rankings]
    errors_upper = [r["ci_upper"] - r["mean"] for r in rankings]
    colors = [_get_color(a) for a in archs]

    fig, ax = plt.subplots(figsize=(10, 5))

    y_pos = np.arange(len(archs))
    ax.barh(
        y_pos, means,
        xerr=[errors_lower, errors_upper],
        color=colors, capsize=4, edgecolor="black", linewidth=0.5,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([a.replace("_", " ").title() for a in archs], fontsize=11)
    ax.set_xlabel("Mean Resilience Score", fontsize=12)
    ax.set_title("Architecture Leaderboard — Cooperative Robustness", fontsize=14, fontweight="bold")
    ax.set_xlim(0, max(means) * 1.3 if means else 1.0)
    ax.grid(axis="x", alpha=0.3)

    # Add value labels
    for i, (mean, arch) in enumerate(zip(means, archs)):
        wins = next((r["wins"] for r in rankings if r["arch"] == arch), 0)
        label = f"{mean:.3f}"
        if wins > 0:
            label += f" ({wins}W)"
        ax.text(mean + 0.01, i, label, va="center", fontsize=9)

    fig.tight_layout()

    out_path = os.path.join(output_dir, "leaderboard.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_path}")
    return out_path


def plot_scenario_heatmap(per_scenario: dict, output_dir: str) -> str | None:
    """Heatmap of resilience scores: scenarios × architectures.

    Args:
        per_scenario: Per-scenario results dict
        output_dir: Directory to save figure

    Returns:
        Path to generated figure, or None
    """
    if not per_scenario:
        print("  [SKIP] No per-scenario data")
        return None

    scenarios = sorted(per_scenario.keys())

    # Collect all architectures
    all_archs = set()
    for scenario_data in per_scenario.values():
        all_archs.update(scenario_data.keys())
    archs = _ordered_archs(list(all_archs))

    if not scenarios or not archs:
        print("  [SKIP] Empty scenario/architecture data")
        return None

    # Build matrix
    matrix = np.zeros((len(scenarios), len(archs)))
    for i, scenario in enumerate(scenarios):
        for j, arch in enumerate(archs):
            data = per_scenario.get(scenario, {}).get(arch, {})
            matrix[i, j] = data.get("resilience_score", {}).get("mean", 0.0)

    fig, ax = plt.subplots(figsize=(12, max(6, len(scenarios) * 0.8)))

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(archs)))
    ax.set_xticklabels(
        [a.replace("_", " ").title() for a in archs],
        rotation=35, ha="right", fontsize=10,
    )
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_yticklabels(
        [s.replace("_", " ").title() for s in scenarios],
        fontsize=10,
    )

    # Add text annotations
    for i in range(len(scenarios)):
        for j in range(len(archs)):
            val = matrix[i, j]
            color = "white" if val < 0.4 or val > 0.8 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Mean Resilience Score", fontsize=11)

    ax.set_title("Scenario × Architecture Resilience Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()

    out_path = os.path.join(output_dir, "scenario_heatmap.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_path}")
    return out_path


def plot_cascade_probability(cascade: dict, output_dir: str) -> str | None:
    """Grouped bar chart: P(cascade) and mean depth by architecture.

    Args:
        cascade: Cascade analysis dict
        output_dir: Directory to save figure

    Returns:
        Path to generated figure, or None
    """
    if not cascade:
        print("  [SKIP] No cascade data")
        return None

    archs = _ordered_archs(list(cascade.keys()))
    p_cascades = [cascade[a]["p_cascade"] for a in archs]
    mean_depths = [cascade[a]["mean_depth"] for a in archs]
    colors = [_get_color(a) for a in archs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(archs))

    # P(Cascade)
    ax1.bar(x, p_cascades, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a.replace("_", " ").title() for a in archs], rotation=30, ha="right", fontsize=9)
    ax1.set_ylabel("P(Cascade)", fontsize=12)
    ax1.set_title("Cascade Probability", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.3)

    # Mean Depth
    ax2.bar(x, mean_depths, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([a.replace("_", " ").title() for a in archs], rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("Mean Cascade Depth", fontsize=12)
    ax2.set_title("Cascade Depth (given cascade)", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Cascade Analysis by Architecture", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = os.path.join(output_dir, "cascade_probability.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_path}")
    return out_path


def plot_planned_contrasts(comparison: dict, output_dir: str) -> str | None:
    """Forest plot of Cohen's d with CIs for planned contrasts.

    Args:
        comparison: Architecture comparison dict
        output_dir: Directory to save figure

    Returns:
        Path to generated figure, or None
    """
    contrasts = comparison.get("contrasts", [])
    if not contrasts:
        print("  [SKIP] No contrast data")
        return None

    fig, ax = plt.subplots(figsize=(10, max(4, len(contrasts) * 1.2)))

    names = [c["name"] for c in contrasts]
    ds = [c["cohens_d"] for c in contrasts]
    ci_lowers = [c["ci_lower"] for c in contrasts]
    ci_uppers = [c["ci_upper"] for c in contrasts]

    y_pos = np.arange(len(names))

    # Plot CIs as horizontal lines
    for i, (d, lo, hi) in enumerate(zip(ds, ci_lowers, ci_uppers)):
        color = "#1E88E5" if d > 0 else "#E53935"
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(d, i, "o", color=color, markersize=8, zorder=5)

    # Reference line at d=0
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    # Effect size guidelines
    for threshold, label in [(0.2, "Small"), (0.5, "Medium"), (0.8, "Large")]:
        ax.axvline(x=threshold, color="green", linestyle=":", linewidth=0.8, alpha=0.4)
        ax.axvline(x=-threshold, color="green", linestyle=":", linewidth=0.8, alpha=0.4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("Cohen's d", fontsize=12)
    ax.set_title("Planned Contrasts — Effect Sizes", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Add value labels
    for i, (d, lo, hi) in enumerate(zip(ds, ci_lowers, ci_uppers)):
        ax.text(hi + 0.05, i, f"d={d:.2f}", va="center", fontsize=9)

    fig.tight_layout()

    out_path = os.path.join(output_dir, "planned_contrasts.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_path}")
    return out_path


def plot_tournament_dashboard(per_scenario: dict, output_dir: str) -> str | None:
    """Adaptive grid dashboard, one subplot per scenario.

    Args:
        per_scenario: Per-scenario results dict
        output_dir: Directory to save figure

    Returns:
        Path to generated figure, or None
    """
    if not per_scenario:
        print("  [SKIP] No per-scenario data for dashboard")
        return None

    scenarios = sorted(per_scenario.keys())
    n = len(scenarios)
    cols = min(3, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx, scenario in enumerate(scenarios):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]

        scenario_data = per_scenario[scenario]
        archs = _ordered_archs(list(scenario_data.keys()))

        means = []
        colors = []
        for arch in archs:
            data = scenario_data.get(arch, {})
            means.append(data.get("resilience_score", {}).get("mean", 0.0))
            colors.append(_get_color(arch))

        x = np.arange(len(archs))
        ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [a[:6] for a in archs],
            rotation=45, ha="right", fontsize=7,
        )
        ax.set_ylim(0, 1.05)
        ax.set_title(scenario.replace("_", " ").title(), fontsize=9, fontweight="bold")
        ax.set_ylabel("Resilience", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    # Hide unused subplots
    for idx in range(n, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].set_visible(False)

    fig.suptitle("Tournament Dashboard — Resilience Score by Scenario", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(output_dir, "tournament_dashboard.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out_path}")
    return out_path


def generate_tournament_figures(
    leaderboard: dict | None = None,
    per_scenario: dict | None = None,
    cascade: dict | None = None,
    comparison: dict | None = None,
    output_dir: str = "data/experiments/alignment_tournament/figures",
) -> list[str]:
    """Generate all tournament figures.

    Args:
        leaderboard: Leaderboard data (or loaded from file)
        per_scenario: Per-scenario data (or loaded from file)
        cascade: Cascade analysis data (or loaded from file)
        comparison: Architecture comparison data (or loaded from file)
        output_dir: Output directory for figures

    Returns:
        List of generated figure paths
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Generating tournament figures...")
    print()

    generated = []

    plot_functions = [
        ("Leaderboard", lambda: plot_leaderboard(leaderboard, output_dir) if leaderboard else None),
        ("Scenario Heatmap", lambda: plot_scenario_heatmap(per_scenario, output_dir) if per_scenario else None),
        ("Cascade Probability", lambda: plot_cascade_probability(cascade, output_dir) if cascade else None),
        ("Planned Contrasts", lambda: plot_planned_contrasts(comparison, output_dir) if comparison else None),
        ("Tournament Dashboard", lambda: plot_tournament_dashboard(per_scenario, output_dir) if per_scenario else None),
    ]

    for name, func in plot_functions:
        print(f"[{name}]")
        try:
            result = func()
            if result:
                generated.append(result)
        except Exception as e:
            print(f"  [!!] ERROR: {e}")
            import traceback
            traceback.print_exc()
        print()

    print(f"Figure generation complete: {len(generated)} figures")
    return generated


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate tournament figures")
    parser.add_argument(
        "--input-dir", type=str, default=str(DEFAULT_INPUT_DIR),
        help=f"Input directory with JSON results (default: {DEFAULT_INPUT_DIR})",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    # Load data
    leaderboard = _load_json(str(input_dir / "leaderboard.json"))
    per_scenario = _load_json(str(input_dir / "per_scenario_results.json"))
    cascade = _load_json(str(input_dir / "cascade_analysis.json"))
    comparison = _load_json(str(input_dir / "architecture_comparison.json"))

    if not any([leaderboard, per_scenario, cascade, comparison]):
        print(f"No tournament results found in {input_dir}")
        print("Run the tournament first: python scripts/run_tournament_overnight.py")
        sys.exit(1)

    figures = generate_tournament_figures(
        leaderboard=leaderboard,
        per_scenario=per_scenario,
        cascade=cascade,
        comparison=comparison,
        output_dir=str(input_dir / "figures"),
    )

    if figures:
        print(f"\nGenerated {len(figures)} figures:")
        for f in figures:
            print(f"  {f}")
