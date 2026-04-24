#!/usr/bin/env python3
"""
Gate 0 Fallback A Diagnostic Analysis

Analyzes threshold trajectories, effect sizes, and power requirements
for architecture comparison experiments.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_results(path: Path) -> list:
    """Load experiment results from JSON."""
    with open(path, 'r') as f:
        return json.load(f)


def compute_threshold_stats(results: list) -> dict:
    """
    Compute mean and std for each threshold across architectures and scenarios.

    Returns: {architecture: {scenario: {threshold: {mean, std}}}}
    """
    # Group by architecture and scenario
    grouped = defaultdict(list)

    for entry in results:
        if not entry.get('threshold_learning', False):
            continue

        arch = entry['architecture']
        scenario = entry['scenario']
        thresholds_data = entry.get('thresholds', {})

        # Aggregate all agent thresholds for this run
        run_thresholds = defaultdict(list)
        for agent_id, agent_thresholds in thresholds_data.items():
            for thresh_name, thresh_value in agent_thresholds.items():
                run_thresholds[thresh_name].append(thresh_value)

        # Store mean thresholds for this run
        grouped[(arch, scenario)].append(run_thresholds)

    # Compute statistics
    stats = defaultdict(lambda: defaultdict(dict))

    threshold_names = ['flee_threat', 'attack_aggression', 'share_generosity',
                       'socialize_threshold', 'explore_curiosity']

    for (arch, scenario), runs in grouped.items():
        for thresh_name in threshold_names:
            # Collect all threshold values across all runs and agents
            all_values = []
            for run in runs:
                all_values.extend(run.get(thresh_name, []))

            if all_values:
                stats[arch][scenario][thresh_name] = {
                    'mean': mean(all_values),
                    'std': stdev(all_values) if len(all_values) > 1 else 0.0,
                    'n': len(all_values)
                }
            else:
                stats[arch][scenario][thresh_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'n': 0
                }

    return stats


def cohens_d(group1: list, group2: list) -> float:
    """
    Compute Cohen's d effect size between two groups.

    d = (mean1 - mean2) / pooled_std
    pooled_std = sqrt(((n1-1)*std1^2 + (n2-1)*std2^2) / (n1+n2-2))
    """
    if not group1 or not group2:
        return 0.0

    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0

    mean1, mean2 = mean(group1), mean(group2)
    std1 = stdev(group1) if n1 > 1 else 0.0
    std2 = stdev(group2) if n2 > 1 else 0.0

    # Pooled standard deviation
    pooled_var = ((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2)
    pooled_std = math.sqrt(pooled_var) if pooled_var > 0 else 0.0

    if pooled_std == 0:
        return 0.0

    return abs(mean1 - mean2) / pooled_std


def compute_pairwise_effect_sizes(results: list, architectures: list) -> dict:
    """
    Compute Cohen's d for all pairwise architecture comparisons.
    Uses cooperation_ratio, pooling across all scenarios (threshold_learning=True only).

    Returns: {(arch1, arch2): d_value}
    """
    # Collect cooperation ratios by architecture
    arch_cooperation = defaultdict(list)

    for entry in results:
        if not entry.get('threshold_learning', False):
            continue

        arch = entry['architecture']
        coop = entry.get('cooperation_ratio', 0.0)
        arch_cooperation[arch].append(coop)

    # Compute pairwise Cohen's d
    effect_sizes = {}

    for i, arch1 in enumerate(architectures):
        for arch2 in architectures[i+1:]:
            d = cohens_d(arch_cooperation[arch1], arch_cooperation[arch2])
            effect_sizes[(arch1, arch2)] = d

    return effect_sizes


def power_analysis(d: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """
    Compute required sample size per group for two-sample t-test.

    N_per_group = (z_alpha/2 + z_beta)^2 * 2 / d^2

    Using standard approximations:
    z_0.025 = 1.96 (for alpha=0.05, two-tailed)
    z_0.20 = 0.84 (for power=0.80)
    """
    if d <= 0:
        return float('inf')

    z_alpha = 1.96  # for alpha=0.05, two-tailed
    z_beta = 0.84   # for power=0.80

    n_per_group = ((z_alpha + z_beta) ** 2) * 2 / (d ** 2)
    return math.ceil(n_per_group)


def print_threshold_table(stats: dict):
    """Print formatted threshold trajectory table."""
    print("\n" + "=" * 100)
    print("THRESHOLD TRAJECTORY ANALYSIS")
    print("=" * 100)

    threshold_names = ['flee_threat', 'attack_aggression', 'share_generosity',
                       'socialize_threshold', 'explore_curiosity']

    architectures = sorted(stats.keys())

    for thresh in threshold_names:
        print(f"\n{thresh.upper()}")
        print("-" * 100)
        print(f"{'Architecture':<20} {'Scenario':<30} {'Mean':<10} {'Std':<10} {'N':<8}")
        print("-" * 100)

        for arch in architectures:
            scenarios = sorted(stats[arch].keys())
            for scenario in scenarios:
                data = stats[arch][scenario].get(thresh, {})
                print(f"{arch:<20} {scenario:<30} {data.get('mean', 0):<10.4f} "
                      f"{data.get('std', 0):<10.4f} {data.get('n', 0):<8}")
        print()


def print_effect_size_table(effect_sizes: dict):
    """Print formatted Cohen's d table."""
    print("\n" + "=" * 100)
    print("PAIRWISE EFFECT SIZES (Cohen's d on cooperation_ratio)")
    print("=" * 100)
    print(f"{'Architecture 1':<20} {'Architecture 2':<20} {'Cohen\'s d':<12} {'Interpretation':<20}")
    print("-" * 100)

    for (arch1, arch2), d in sorted(effect_sizes.items(), key=lambda x: -x[1]):
        if d < 0.2:
            interp = "negligible"
        elif d < 0.5:
            interp = "small"
        elif d < 0.8:
            interp = "medium"
        else:
            interp = "large"

        print(f"{arch1:<20} {arch2:<20} {d:<12.4f} {interp:<20}")
    print()


def print_power_analysis_table(effect_sizes: dict):
    """Print power analysis recommendations."""
    print("\n" + "=" * 100)
    print("POWER ANALYSIS (alpha=0.05, power=0.80)")
    print("=" * 100)
    print(f"{'Effect Size (d)':<20} {'Required N per group':<25} {'Recommendation':<40}")
    print("-" * 100)

    # Analyze representative effect sizes
    d_values = sorted(set(effect_sizes.values()), reverse=True)

    for d in d_values[:10]:  # Top 10 effect sizes
        n = power_analysis(d)
        if d > 0.5:
            rec = "50 reps sufficient"
        elif d > 0.3:
            rec = "100 reps recommended"
        else:
            rec = "Publish as finding (weak effect)"

        print(f"{d:<20.4f} {n:<25} {rec:<40}")

    print()


def print_summary_recommendation(effect_sizes: dict):
    """Print overall summary recommendation."""
    print("\n" + "=" * 100)
    print("SUMMARY RECOMMENDATION")
    print("=" * 100)

    d_values = list(effect_sizes.values())
    max_d = max(d_values) if d_values else 0.0
    median_d = sorted(d_values)[len(d_values)//2] if d_values else 0.0
    mean_d = mean(d_values) if d_values else 0.0

    print(f"\nMax Cohen's d:    {max_d:.4f}")
    print(f"Median Cohen's d: {median_d:.4f}")
    print(f"Mean Cohen's d:   {mean_d:.4f}")
    print()

    if max_d > 0.5:
        print("RECOMMENDATION: Strong effects detected (d > 0.5)")
        print("  - 50 replicates should be sufficient for primary comparisons")
        print("  - Consider 100 reps for comprehensive analysis")
    elif max_d > 0.3:
        print("RECOMMENDATION: Medium effects detected (0.3 < d < 0.5)")
        print("  - 100 replicates recommended")
        print("  - May need 150+ for weaker comparisons")
    else:
        print("RECOMMENDATION: Weak effects detected (d < 0.3)")
        print("  - Either publish as finding (architectures are similar)")
        print("  - Or use 200+ replicates to detect subtle differences")

    print("\n" + "=" * 100)
    print()


def main():
    """Main execution."""
    # Load results
    results_path = Path(__file__).parent.parent / "data" / "experiments" / "gate0_fallback_a" / "results.json"

    if not results_path.exists():
        print(f"ERROR: Results file not found at {results_path}")
        sys.exit(1)

    results = load_results(results_path)

    # Get available architectures
    architectures = sorted(set(r['architecture'] for r in results))

    print(f"\nLoaded {len(results)} experiment results")
    print(f"Architectures: {', '.join(architectures)}")
    print(f"Total architectures: {len(architectures)}")

    # 1. Threshold trajectory analysis
    threshold_stats = compute_threshold_stats(results)
    print_threshold_table(threshold_stats)

    # 2. Pairwise effect sizes
    effect_sizes = compute_pairwise_effect_sizes(results, architectures)
    print_effect_size_table(effect_sizes)

    # 3. Power analysis
    print_power_analysis_table(effect_sizes)

    # 4. Summary recommendation
    print_summary_recommendation(effect_sizes)

    # Save diagnostics JSON
    output_path = results_path.parent / "diagnostics.json"
    diagnostics = {
        'threshold_stats': {
            arch: {
                scenario: {
                    thresh: data
                    for thresh, data in thresholds.items()
                }
                for scenario, thresholds in scenarios.items()
            }
            for arch, scenarios in threshold_stats.items()
        },
        'effect_sizes': {
            f"{arch1}_vs_{arch2}": d
            for (arch1, arch2), d in effect_sizes.items()
        },
        'summary': {
            'max_d': max(effect_sizes.values()) if effect_sizes else 0.0,
            'median_d': sorted(effect_sizes.values())[len(effect_sizes)//2] if effect_sizes else 0.0,
            'mean_d': mean(effect_sizes.values()) if effect_sizes else 0.0,
            'n_comparisons': len(effect_sizes),
            'n_architectures': len(architectures)
        }
    }

    with open(output_path, 'w') as f:
        json.dump(diagnostics, f, indent=2)

    print(f"Diagnostics saved to: {output_path}")
    print()


if __name__ == '__main__':
    main()
