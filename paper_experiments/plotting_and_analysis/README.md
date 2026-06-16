# Plotting & analysis pipeline

Each script regenerates exactly one figure section of the companion website
(or, in two cases, a CSV that feeds an interactive widget). They all read
from `paper_experiments/artifacts/` (or `runs/` if you just retrained) and
write a single output named identically to the website asset.

The six scripts that produce comparison curves or aggregated rankings also
write a short markdown "takeaway" — and, where applicable, a summary CSV —
to `paper_experiments/figures/analysis/`. These are the same per-experiment
analyses the upstream pipeline produced, kept here for the researcher
audience; the website itself only needs the PNGs.

## Static-PNG scripts , one website figure each

The PNG filename matches `OR-benchmark-website/assets/figures/<name>.png` 1:1.

| Script | Website figure(s) produced | Analysis output(s) |
| --- | --- | --- |
| `two_class_queue_policies.py` | `cs1_no_slow_policy.{png,pdf}`, `cs1_k8_k25_policy.{png,pdf}`, `cs1_k10_k10_policy.{png,pdf}` | — |
| `n_model_policies.py` | `cs2_normal_dp.{png,pdf}`, `cs2_normal_ppo.{png,pdf}`, `cs2_surge_ppo.{png,pdf}` | — |
| `algorithm_families.py` | `algo_compare.{png,pdf}`  (smoothed eval curves; T=5000) | `analysis/algo_compare.md`, `analysis/algo_compare_summary.csv` |
| `hyperparam_curves_A_E.py` | `hyperparam_curves.{png,pdf}`  (smoothed eval curves on `cs1_slowdown_symmetric`) | `analysis/hyperparam_curves.md` |
| `hyperparam_activation_stability.py` | `relu_vs_tanh.{png,pdf}`  (top-3 smoothed eval curves) | `analysis/relu_vs_tanh.md`, `analysis/relu_vs_tanh_summary.csv` |
| `policy_class_restriction.py` | `masking.{png,pdf}`  (2-panel best-of-sweep eval) | `analysis/masking.md`, `analysis/masking_summary.csv` |

## CSV-only scripts , feed the website's interactive widgets

The website renders the cross-instance matrix and the 12-config heatmap as
interactive widgets in JavaScript; the static PNGs are not used. These two
scripts therefore emit CSVs only, to `paper_experiments/figures/data/`.

| Script | Widget data | Analysis output |
| --- | --- | --- |
| `cross_instance_robustness.py` | `data/cs1_transfer.csv`  (CS1 5x5 transfer matrix; runs MC simulation) | `analysis/cs1_transfer.md` |
| `hyperparam_grid_12.py` | `data/cs1_hp_grid_costs.csv`  (final cost per config x instance) | `analysis/hyperparam_grid_12.md` |

## Supporting modules

| Module | Purpose |
| --- | --- |
| `_data_root.py` | Resolves where training outputs live (`OR_BENCH_DATA_ROOT` -> `paper_experiments/artifacts/` -> `./runs/`). |
| `common.py` | Shared data loaders, `RunData` dataclass, `FIGS_DIR`. |
| `paper_style.py` | Matplotlib rc settings (fonts, sizes) so all figures look identical. |
| `_plot_lib/plot_utils.py` | Policy-grid computation + heatmap renderers (used by `two_class_queue_policies` and `n_model_policies`). |
| `_plot_lib/runs.py` | Registry mapping CS scenarios to concrete result directories. |

## Running

```bash
# Every figure + CSV (uses the helper script's parallel-safe loop):
bash ../scripts/make_figures.sh

# A single figure:
python -m paper_experiments.plotting_and_analysis.algorithm_families
```

## Output layout

```
paper_experiments/figures/
|-- cs1_no_slow_policy.{png,pdf}
|-- cs1_k8_k25_policy.{png,pdf}
|-- cs1_k10_k10_policy.{png,pdf}
|-- cs2_normal_dp.{png,pdf}
|-- cs2_normal_ppo.{png,pdf}
|-- cs2_surge_ppo.{png,pdf}
|-- algo_compare.{png,pdf}
|-- hyperparam_curves.{png,pdf}
|-- relu_vs_tanh.{png,pdf}
|-- masking.{png,pdf}
|-- data/                                # widget-feeding CSVs (used by the website)
|   |-- cs1_transfer.csv
|   +-- cs1_hp_grid_costs.csv
+-- analysis/                            # per-experiment takeaways + summary CSVs
    |-- algo_compare.md
    |-- algo_compare_summary.csv
    |-- cs1_transfer.md
    |-- hyperparam_curves.md
    |-- hyperparam_grid_12.md
    |-- masking.md
    |-- masking_summary.csv
    |-- relu_vs_tanh.md
    +-- relu_vs_tanh_summary.csv
```

PNG/PDF names match the website's `assets/figures/` 1:1; the website team can
copy them in place without renaming. `data/` and `analysis/` are local
outputs — only the figures and `data/*.csv` are consumed by the website.
