# Artifacts

Small precomputed inputs that the analysis pipeline reads. Larger result
bundles are hosted as GitHub Releases on this repo and fetched on demand.

## What's shipped in-repo (always available)

| Path | Content |
| --- | --- |
| `cs2/dp_policies/*.npz` | DP-optimal policies + threshold-baseline costs for N-Model. |
| `cs1/summaries/*.csv` | Aggregated CSV summaries used by the cross-instance analysis. |
| `cs2/summaries/*.csv` | Aggregated CSV summaries used by the algorithm-families analysis. |

Total in-repo size: ~3 MB.

## What lives in GitHub Releases

The per-config `results.json` bundles (one per `(instance, config)` PPO run)
are too numerous for the repo tree. They live as release assets:

| Tarball | Source |
| --- | --- |
| `cs1-results-v1.tar.gz` | All `sweep_results_*/<config>/{results.json, model_*.pt}` for CS1. |
| `cs2-results-v1.tar.gz` | All `results_cs2_setting2_*/<config>/{results.json, model_*.pt}` for CS2. |

Fetch them with:

```bash
bash ../scripts/fetch_artifacts.sh
```

Files unpack into the same `cs1/results/` and `cs2/results/` subdirectories.

## Custom data location

If you trained the experiments yourself (Tier 2 or Tier 3), point the
analysis at your runs directory:

```bash
OR_BENCH_DATA_ROOT=/path/to/runs python -m paper_experiments.plotting_and_analysis.algorithm_families
```

Resolution order is documented in
[`paper_experiments/plotting_and_analysis/_data_root.py`](../plotting_and_analysis/_data_root.py).
