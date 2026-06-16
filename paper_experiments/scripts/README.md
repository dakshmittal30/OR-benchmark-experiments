# Orchestration scripts

Bash entry points for training sweeps and figure regeneration.

## Top-level

| Script | What it does |
| --- | --- |
| `make_figures.sh` | Runs every analysis script in sequence; outputs land in `paper_experiments/figures/`. |
| `fetch_artifacts.sh` | Downloads and verifies the larger result tarballs from GitHub Releases into `paper_experiments/artifacts/`. |
| `_lib.sh` | Shared helpers (GPU round-robin, sanity check, logging). Sourced by every other script. |

## Training scripts

### CS1 — Two-class single-server queue

| Script | Type | Reproduces |
| --- | --- | --- |
| `train/cs1/ppo_grid_12.sh` | sweep | 3 × 2 × 2 hyperparameter grid (12 configs × 5 instances). Feeds the 12 × 5 heatmap. |
| `train/cs1/ppo_curves_A_E.sh` | sweep | A–E single-instance configs. Feeds the eval-curves figure. |
| `train/cs1/ppo_activation_stability.sh` | sweep | ReLU vs Tanh comparison. |
| `train/cs1/ppo_no_mask_no_workcons.sh` | sweep | Masking ablation. |
| `train/cs1/reinforce_sweep.sh` | sweep | REINFORCE (with baseline). |
| `train/cs1/reinforce_nobaseline_sweep.sh` | sweep | REINFORCE (no baseline). |
| `train/cs1/ppo_single_classical.sh` | single | Final PPO config for the `cs1_no_slow_policy.png` heatmap. |
| `train/cs1/ppo_single_asymmetric.sh` | single | Final PPO config for the asymmetric (k₁=8, k₂=25) heatmap. |
| `train/cs1/ppo_single_symmetric.sh` | single | Final PPO config for the symmetric (k₁=k₂=10) heatmap. |

### CS2 — N-Model

| Script | Type | Reproduces |
| --- | --- | --- |
| `train/cs2/ppo_T5000.sh` | sweep | T = 5000 PPO sweep. Feeds the algorithm-families figure. |
| `train/cs2/ppo_T1500.sh` | sweep | T = 1500 PPO sweep. Used for surge + algo-compare. |
| `train/cs2/algo_compare_T1500.sh` | sweep | PPO + REINFORCE + pathwise at T = 1500. |
| `train/cs2/ppo_no_mask_no_workcons.sh` | sweep | CS2 masking ablation. |
| `train/cs2/reinforce_T5000.sh` | sweep | REINFORCE (both variants via `--baseline`). |
| `train/cs2/reinforce_T1500.sh` | sweep | REINFORCE at T = 1500. |
| `train/cs2/pathwise.sh` | single | Pathwise gradient via QueueTorch (`external/QueueTorch/`). Defaults to the `algo_compare` figure's config (`sweep_cs2_matched/ppg_softmax_matched_lr1e3_t010_b1.yaml`); pass `-e ... -m ...` to override. |
| `train/cs2/dp_baseline.sh` | single | DP optimum + static-threshold. **CPU only.** |
| `train/cs2/ppo_single_stationary.sh` | single | Final PPO config for the N-model stationary panel. |
| `train/cs2/ppo_single_surge.sh` | single | Final PPO config for the N-model surge panel. |

## Conventions

- The shell entry points are intentionally thin: they load a config YAML
  from `configs/` and call into `python -m or_benchmark.<cs>.<train_module>`.
  See each script's source for the specific invocation.
- See the *Compute budget* section of `docs/running_experiments.md` for per-script wall-time estimates.

## Controlling the GPU set

Each sweep script auto-discovers `NUM_GPUS = torch.cuda.device_count()` and
runs at most that many jobs in parallel (one per GPU, assigned round-robin
via `gpu_pick`). Override via environment variables before invoking the
script:

| Env var | Effect |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2,5` | Restrict to specific GPUs (standard CUDA convention). Auto-sets `NUM_GPUS=2`. |
| `NUM_GPUS=4` | Cap parallelism at 4 regardless of how many GPUs are visible. |
| `NUM_GPUS=0` | Force sequential CPU execution (single job at a time). |
| `OR_BENCH_OUTPUT_ROOT=/path` | Where `results.json` / checkpoints land (default: `./runs/`). |

Examples:

```bash
# Use only GPUs 2 and 5 of an 8-GPU box
CUDA_VISIBLE_DEVICES=2,5 bash scripts/train/cs1/ppo_grid_12.sh

# Split a box: CS1 on GPUs 0-3, CS2 on GPUs 4-7 (run in separate terminals)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train/cs1/ppo_grid_12.sh
CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/train/cs2/ppo_T5000.sh

# Cap parallelism without restricting which GPUs the OS may schedule on
NUM_GPUS=2 bash scripts/train/cs1/ppo_grid_12.sh

# CPU-only, slow but works on a laptop
NUM_GPUS=0 bash scripts/train/cs1/ppo_curves_A_E.sh
```
