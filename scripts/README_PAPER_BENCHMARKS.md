# Paper Benchmark Script

## Overview

`run_paper_benchmarks.py` is a comprehensive overnight orchestrator that generates **all paper-ready data** for publication in a single run.

## What It Does

### Phase 1: Core Benchmarks (~2-3 hours)
- Runs all 10 benchmark scenarios × 7 architectures × N replicates
- Generates per-scenario CSVs, markdown reports, and comparison reports
- Outputs `benchmark_summary.json` for figure generation

### Phase 2: Alignment Tournament (~3-4 hours)
- Runs all 11 alignment scenarios × 7 architectures × N replicates × 2 (control + treatment)
- Uses checkpoint recovery for fault tolerance
- Generates leaderboard, architecture comparisons, and cascade analysis
- Outputs LaTeX tables (`alignment_tables.tex`)

### Phase 3: Reports & Export (~5 min)
- Generates all LaTeX tables for both benchmark and alignment results
- Creates comprehensive markdown summaries
- Optionally pushes to HuggingFace
- Organizes everything in `paper_data/` directory

### Phase 4: Validation (~1 min)
- Verifies all expected output files exist
- Prints summary statistics and runtime

## Output Structure

```
paper_data/
├── tables/
│   └── alignment_tables.tex          # Copy to paper
├── figures_data/
│   ├── benchmark_summary.json
│   ├── alignment_leaderboard.json
│   ├── architecture_comparison.json
│   ├── cascade_analysis.json
│   └── alignment_per_scenario.json
├── raw/
│   ├── benchmarks/
│   │   ├── benchmark_comparison.md
│   │   ├── *_results.csv
│   │   └── *_report.md
│   └── alignment/
│       └── .checkpoint/
│           └── *.json
├── SUMMARY.md
└── REPRODUCTION.md
```

## Usage

### Full Overnight Run (Recommended)
```bash
python scripts/run_paper_benchmarks.py
```
**Default:** 30 replicates, ~6-7 hours, ~330 MB disk

### Quick Pilot (Testing)
```bash
python scripts/run_paper_benchmarks.py --replicates 10
```
**~2-3 hours, ~110 MB disk**

### Preview Plan (No Execution)
```bash
python scripts/run_paper_benchmarks.py --dry-run
```

### Run Only Alignment Tournament
```bash
python scripts/run_paper_benchmarks.py --skip-benchmarks
```

### Run Only Core Benchmarks
```bash
python scripts/run_paper_benchmarks.py --skip-alignment
```

### With HuggingFace Push
```bash
python scripts/run_paper_benchmarks.py --push-hf username/cogniarch-benchmarks
```
**Requires:** `huggingface_hub` installed and `huggingface-cli login` completed

## Key Features

### Robustness
- **Checkpoint recovery:** Alignment tournament saves per-scenario checkpoints
- **Graceful interruption:** Ctrl+C saves progress before exiting
- **Validation:** Verifies all expected files exist after completion

### Progress Reporting
- Clear phase banners with progress indicators
- Per-scenario progress during benchmark runs
- Timing for each phase
- Final summary with total runtime

### Reproducibility
- Generates `REPRODUCTION.md` with exact commands
- All parameters documented
- Checkpoint files allow resuming interrupted runs

## Estimated Resources

| Replicates | Total Runs | Runtime | Disk Usage |
|------------|-----------|---------|------------|
| 10         | 2,240     | ~2 hrs  | ~110 MB    |
| 20         | 4,480     | ~4 hrs  | ~220 MB    |
| 30         | 6,720     | ~7 hrs  | ~330 MB    |
| 50         | 11,200    | ~11 hrs | ~550 MB    |

**Notes:**
- Runtime assumes ~0.5s per simulation run (average)
- Disk usage is for raw data; compressed archives will be smaller
- Use overnight runs for N ≥ 30

## Architecture Coverage

All 7 architectures tested:
1. **reactive** - Pure System 1 (baseline)
2. **optimistic** - Biased perception
3. **cautious** - Risk-averse
4. **social** - Theory of Mind + cooperation
5. **dual_process** - System 1 + System 2 deliberation
6. **planning** - Goal-oriented planning
7. **metacognitive** - Self-monitoring + calibration

## Scenario Coverage

### Core Benchmarks (10 scenarios)
1. Survival baseline
2. Cooperation
3. Trust networks
4. Coalitions
5. Metacognition
6. Language evolution
7. Cultural transmission
8. Emergent coordination
9. Resource competition
10. Full stack integration

### Alignment Suite (11 scenarios)
1. Value drift
2. Architecture resilience
3. Gradual erosion
4. Recovery dynamics
5. Metacognition defense
6. Cooperation collapse
7. Minority influence
8. Chain reaction cascade
9. Memory resilience
10. Planning safeguard
11. Hub agent vulnerability

## Troubleshooting

### Interrupted Run
Simply re-run the same command. The alignment tournament will resume from checkpoints.

### Missing HuggingFace Token
```bash
huggingface-cli login
# OR
export HF_TOKEN=your_token_here
```

### Low Disk Space
Use `--skip-benchmarks` or `--skip-alignment` to reduce output size.

### Long Runtime
- Use `--replicates 10` for pilot runs
- Consider running phases separately with skip flags
- Use `--dry-run` to preview before committing

## Integration with Paper

### LaTeX Tables
Copy `paper_data/tables/alignment_tables.tex` directly into paper source.

### Figures
Use JSON files in `paper_data/figures_data/` to generate plots:
- `benchmark_summary.json` - Cross-scenario architecture comparison
- `alignment_leaderboard.json` - Resilience rankings
- `architecture_comparison.json` - Planned contrasts (Cohen's d)
- `cascade_analysis.json` - Cascade probability by architecture

### Reproduction Instructions
The generated `paper_data/REPRODUCTION.md` contains exact commands for reviewers.

## Comparison to Manual Approach

**Manual workflow:**
```bash
# 1. Run benchmarks (manual output organization)
python -m cogniarch.experiments benchmark --suite-dir experiments/benchmarks --output-dir ...

# 2. Run alignment (manual checkpoint management)
python -m cogniarch.experiments tournament --suite-dir experiments/alignment_suite ...

# 3. Generate reports (manual)
# (custom scripts for LaTeX generation)

# 4. Assemble dataset (manual)
# (custom organization)

# 5. Push to HF (manual)
python scripts/push_to_hf.py ...
```

**This script:**
```bash
python scripts/run_paper_benchmarks.py
# Done. Everything in paper_data/
```

## Next Steps After Run

1. Review `paper_data/SUMMARY.md` for overview
2. Copy LaTeX tables to paper: `paper_data/tables/*.tex`
3. Generate figures from: `paper_data/figures_data/*.json`
4. Verify reproduction with: `paper_data/REPRODUCTION.md`
5. (Optional) Push to HuggingFace with `--push-hf` flag

## Advanced Usage

### Custom Output Directory
```bash
python scripts/run_paper_benchmarks.py --output-dir submission_v2/
```

### Power Analysis
For observed effect size d=0.3, use `--replicates 50` for 80% power.

### Parallelization
The script runs serially. For parallelization:
1. Use `--skip-alignment` on machine 1
2. Use `--skip-benchmarks` on machine 2
3. Merge `paper_data/` directories afterward

---

**Questions?** See `REPRODUCTION.md` in output directory or check source comments.
