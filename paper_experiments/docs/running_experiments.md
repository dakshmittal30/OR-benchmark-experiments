# Running the experiments

This is the step-by-step companion to `paper_experiments/scripts/`. For each
website figure it tells you which training command produced the data, which
analysis command renders the figure, where the inputs/outputs live on disk,
and how much compute the training step costs.

The document has four sections:

1. [Setup](#1-setup) , one-time install
2. [Per-figure reproduction](#2-per-figure-reproduction) , train + render commands per figure
3. [Data layout](#3-data-layout) , where training outputs live and the `results.json` schema
4. [Compute budget](#4-compute-budget) , wall-time per training script
5. [Seeds & determinism](#5-seeds--determinism)

---

## 1. Setup

```bash
conda env create -f environment.yml   # installs or_benchmark + QueueTorch
conda activate or-benchmark
```

Pip-only users (no conda) instead:

```bash
python -m venv .venv && source .venv/bin/activate  # Python 3.10–3.12
pip install -e .                                    # or_benchmark
pip install -e external/QueueTorch                  # vendored QueueTorch
```

## Tier-1 fast path (no training)

If you already downloaded the artifact tarballs from GitHub Releases, you
can skip training entirely:

```bash
bash paper_experiments/scripts/fetch_artifacts.sh
bash paper_experiments/scripts/make_figures.sh
```

---

## 2. Per-figure reproduction

> **⚠️ Known limitation — training-to-analysis bridge.** The training shell
> scripts in this section write to
> `$OR_BENCH_OUTPUT_ROOT/cs{1,2}/<label>/results.json`, while the analysis
> scripts read from the legacy layout
> `$OR_BENCH_DATA_ROOT/cs{1,2}/results/<sweep_name>/<config>/results.json`.
> The `results.json` schema itself is identical — only the directory
> conventions differ. So **`bash train/.../foo.sh && python -m paper_experiments.plotting_and_analysis.bar`
> will not work end-to-end without manually moving the fresh outputs into the
> expected layout** (or pointing `OR_BENCH_DATA_ROOT` at a tree already in
> that shape — e.g., `paper_experiments/artifacts/`). Wiring the two ends
> together is straightforward (`_lib.sh` helper + per-script `--outdir`
> tweak; see commit history / TODO) but has not been done. The commands
> below describe the *intended* Tier-2 flow.

### Figure map at a glance

| Website page | Output (under `figures/`) | Analysis script | Training scripts |
| --- | --- | --- | --- |
| Two-class single-server queue | `cs1_no_slow_policy.{png,pdf}` | `two_class_queue_policies.py` | `train/cs1/ppo_single_classical.sh` |
| Two-class single-server queue | `cs1_k8_k25_policy.{png,pdf}` | `two_class_queue_policies.py` | `train/cs1/ppo_single_asymmetric.sh` |
| Two-class single-server queue | `cs1_k10_k10_policy.{png,pdf}` | `two_class_queue_policies.py` | `train/cs1/ppo_single_symmetric.sh` |
| Two-class single-server queue | `data/cs1_transfer.csv` (interactive matrix on website) | `cross_instance_robustness.py` | `train/cs1/ppo_grid_12.sh` |
| N-Model | `cs2_normal_dp.{png,pdf}` | `n_model_policies.py` | `train/cs2/dp_baseline.sh` |
| N-Model | `cs2_normal_ppo.{png,pdf}` | `n_model_policies.py` | `train/cs2/ppo_single_stationary.sh` |
| N-Model | `cs2_surge_ppo.{png,pdf}` | `n_model_policies.py` | `train/cs2/ppo_single_surge.sh` |
| Algorithm families | `algo_compare.{png,pdf}` | `algorithm_families.py` | `train/cs2/ppo_T5000.sh`, `train/cs2/reinforce_T5000.sh`, `train/cs2/pathwise.sh` |
| Hyperparameter sensitivity | `hyperparam_curves.{png,pdf}` | `hyperparam_curves_A_E.py` | `train/cs1/ppo_curves_A_E.sh` |
| Hyperparameter sensitivity | `data/cs1_hp_grid_costs.csv` (interactive heatmap on website) | `hyperparam_grid_12.py` | `train/cs1/ppo_grid_12.sh` |
| Hyperparameter sensitivity | `relu_vs_tanh.{png,pdf}` | `hyperparam_activation_stability.py` | `train/cs1/ppo_activation_stability.sh` |
| Restricting the policy class | `masking.{png,pdf}` | `policy_class_restriction.py` | `train/cs1/ppo_no_mask_no_workcons.sh`, `train/cs2/ppo_no_mask_no_workcons.sh` |

All filenames match `OR-benchmark-website/assets/figures/<name>.png` 1:1. Two
scripts emit CSVs only (`figures/data/`): the cross-instance matrix and the
12-config grid are rendered as interactive widgets by the website's
JavaScript, not as static images.

Six of the eight scripts also emit a short per-experiment **takeaway**
markdown (and a summary CSV where applicable) under
`figures/analysis/`. The website doesn't consume these, but they capture the
quantitative comparisons — best-of-sweep configs, Δ-from-DP-optimal,
off-diagonal transfer ratios, ranking tables — that the upstream pipeline
shipped alongside each figure.

### Two-class single-server queue , policy heatmaps (3 panels)

```bash
bash paper_experiments/scripts/train/cs1/ppo_single_classical.sh
bash paper_experiments/scripts/train/cs1/ppo_single_asymmetric.sh
bash paper_experiments/scripts/train/cs1/ppo_single_symmetric.sh

python -m paper_experiments.plotting_and_analysis.two_class_queue_policies
```

### Cross-instance robustness

Depends on the full CS1 12-config grid having been trained on all 5 instances:

```bash
bash paper_experiments/scripts/train/cs1/ppo_grid_12.sh        # tens of GPU-days
python -m paper_experiments.plotting_and_analysis.cross_instance_robustness
```

### N-Model , policy panels

```bash
bash paper_experiments/scripts/train/cs2/dp_baseline.sh             # CPU only
bash paper_experiments/scripts/train/cs2/ppo_single_stationary.sh
bash paper_experiments/scripts/train/cs2/ppo_single_surge.sh

python -m paper_experiments.plotting_and_analysis.n_model_policies
```

### Algorithm families

```bash
bash paper_experiments/scripts/train/cs2/ppo_T5000.sh           # PPO curves
bash paper_experiments/scripts/train/cs2/reinforce_T5000.sh     # both REINFORCE variants
bash paper_experiments/scripts/train/cs2/pathwise.sh            # QueueTorch pathwise

python -m paper_experiments.plotting_and_analysis.algorithm_families
```

### Hyperparameter sensitivity (3 panels)

```bash
bash paper_experiments/scripts/train/cs1/ppo_grid_12.sh
bash paper_experiments/scripts/train/cs1/ppo_curves_A_E.sh
bash paper_experiments/scripts/train/cs1/ppo_activation_stability.sh

python -m paper_experiments.plotting_and_analysis.hyperparam_grid_12
python -m paper_experiments.plotting_and_analysis.hyperparam_curves_A_E
python -m paper_experiments.plotting_and_analysis.hyperparam_activation_stability
```

### Restricting the policy class

```bash
bash paper_experiments/scripts/train/cs1/ppo_no_mask_no_workcons.sh
bash paper_experiments/scripts/train/cs2/ppo_no_mask_no_workcons.sh

python -m paper_experiments.plotting_and_analysis.policy_class_restriction
```

---

## 3. Data layout

The analysis pipeline reads training-run outputs from a single root
directory. Resolution order (centralized in
`paper_experiments/plotting_and_analysis/_data_root.py`):

1. `OR_BENCH_DATA_ROOT` env var, if set.
2. `paper_experiments/artifacts/` shipped with this repo (small artifacts).
3. `./runs/` relative to the current working directory (where Tier 2/3
   training writes its outputs).

### Directory layout under the data root

```
<root>/
├── cs1/
│   ├── results/
│   │   ├── sweep_results_respective_slow_mu21_no_slow/
│   │   │   ├── baseline/results.json
│   │   │   ├── hp_grid_01/results.json
│   │   │   └── ...
│   │   ├── sweep_results_respective_slow_mu21_k8_k25/   (same structure)
│   │   ├── sweep_results_respective_slow_mu21_k8_k200/
│   │   ├── sweep_results_respective_slow_mu21_k10_k10/
│   │   ├── sweep_results_respective_slow_mu21_k20_k20/
│   │   └── sweep_results_no_mask_no_workcons_mu21_k10_k10/
│   └── summaries/
│       └── cross_instance_transfer.csv
└── cs2/
    ├── results/
    │   ├── results_cs2_setting2_normal_T5000/ppo/<config>/results.json
    │   ├── results_cs2_setting2_normal_T1500_*/
    │   ├── results_cs2_setting2_slowdown_*/
    │   └── ...
    ├── summaries/
    │   ├── algorithm_families_T5000.csv
    │   └── policy_class_restriction.csv
    └── dp_policies/
        └── n_model_dp_*_results.npz
```

### `results.json` schema

Each training run writes a `results.json` containing at least:

```json
{
  "config": { ... },                  // resolved PPOConfig / REINFORCEConfig
  "baselines": {                       // computed once at the start of each run
    "random":  { "cost_rate": 70.21, "ci_half_width": 5.19 },
    "cmu":     { "cost_rate": 66.54, "ci_half_width": 2.59 },
    "rev_cmu": { "cost_rate": 95.60, "ci_half_width": 6.78 }
  },
  "training": [                        // per-iteration history
    { "iter": 0, "train_cost": ..., "eval_cost": ... },
    ...
  ],
  "best_eval_cost":  7.25,
  "final_eval_cost": 7.32,
  "wall_time_seconds": 41260,
  ...
}
```

Different scripts add slightly different fields (e.g. CS2 adds `dp_baseline`
and `static_threshold`), but `config`, `baselines`, `training`,
`best_eval_cost`, `final_eval_cost` are universal.

The full schema (with all per-run fields) is implicit in
`or_benchmark.cs1.experiment_ppo_work_cons` and
`or_benchmark.cs2.experiment_ppo_work_cons`; see the `save_results()` calls.

---

## 4. Compute budget

Rough wall-time estimates per training script. Assumes one job per GPU.

### CS1

| Script | Configs | GPUs | Wall-time per config | Total wall-time (4 GPUs) |
| --- | --- | --- | --- | --- |
| `train/cs1/ppo_grid_12.sh` | 12 x 5 instances | 4-8 | 11 h (batch 50) - 41 h (batch 200) | days |
| `train/cs1/ppo_curves_A_E.sh` | 5 | 1-4 | 2-4 h | ~5 h |
| `train/cs1/ppo_activation_stability.sh` | ~8 | 4 | 2-4 h | ~10 h |
| `train/cs1/ppo_no_mask_no_workcons.sh` | 4 | 2 | 2-4 h | ~5 h |
| `train/cs1/reinforce_sweep.sh` | 9 | 4 | 1-2 h | ~5 h |
| `train/cs1/reinforce_nobaseline_sweep.sh` | 9 | 4 | 1-2 h | ~5 h |
| `train/cs1/ppo_single_*.sh` (3 scripts) | 1 each | 1 | 2-4 h | per script |

### CS2

| Script | Configs | GPUs | Wall-time per config | Total wall-time (4 GPUs) |
| --- | --- | --- | --- | --- |
| `train/cs2/ppo_T5000.sh` | 9 | 8 | ~5-6 days | weeks |
| `train/cs2/ppo_T1500.sh` | 9 | 8 | ~37 h | days |
| `train/cs2/algo_compare_T1500.sh` | 9 | 8 | ~37 h | days |
| `train/cs2/ppo_no_mask_no_workcons.sh` | 2 | 2 | ~37 h | ~3 days |
| `train/cs2/reinforce_T5000.sh` | 6 | 4 | similar to PPO | weeks |
| `train/cs2/reinforce_T1500.sh` | 6 | 4 | similar to PPO | ~3 days |
| `train/cs2/pathwise.sh` | 6 | 4 | ~1-2 days each | ~3 days |
| `train/cs2/dp_baseline.sh` | , | CPU | minutes | minutes |
| `train/cs2/ppo_single_stationary.sh` | 1 | 1 | ~5-6 days | per script |
| `train/cs2/ppo_single_surge.sh` | 1 | 1 | ~37 h | per script |

### Tier 1 (analysis only)

`bash scripts/make_figures.sh` runs every analysis script. Total: about 5
minutes on a single CPU.

---

## 5. Seeds & determinism

Each trainer accepts `--seed`. The seeds used for the figures on the
website are recorded in the corresponding `configs/final_configs/*.yaml`
file. Exact-pixel figure match across CUDA versions is not guaranteed; the
*qualitative* match (policy shape, ranking of methods) is robust.
