# Configs

Three flavours, deliberately separated so users can find the right thing fast.

## `networks/`

The **environment / model parameters** for each setting the paper studies.
Each YAML matches the cfg dict consumed by the env (`TwoClassAsymmetricSlowdownEnv` for CS1, `TwoQueueTwoServerNEnv` for CS2).

### CS1 , Two-class single-server queue (15 instances, 1:1 with the original `ENV_CONFIGS` dict)

| File | Original key | mu_2 | (k1, k2) |
| --- | --- | --- | --- |
| `cs1_k8_k25.yaml` | `k8_k25` | 2.0001 (symmetric) | (8, 25) |
| `cs1_k8_k200.yaml` | `k8_k200` | 2.0001 | (8, 200) |
| `cs1_k10_k10.yaml` | `k10_k10` | 2.0001 | (10, 10) |
| `cs1_k20_k20.yaml` | `k20_k20` | 2.0001 | (20, 20) |
| `cs1_no_slow.yaml` | `no_slow` | 2.0001 | (500, 500) , slowdown disabled |
| `cs1_slowdown_asymmetric.yaml` | `mu21_k8_k25` | 2.1 (slight asymmetry) | (8, 25) |
| `cs1_slowdown_k8_200.yaml` | `mu21_k8_k200` | 2.1 | (8, 200) |
| `cs1_slowdown_symmetric.yaml` | `mu21_k10_k10` | 2.1 | (10, 10) |
| `cs1_slowdown_k20_20.yaml` | `mu21_k20_k20` | 2.1 | (20, 20) |
| `cs1_classical.yaml` | `mu21_no_slow` | 2.1 | (500, 500) , slowdown disabled |
| `cs1_mu25_k8_k25.yaml` | `mu25_k8_k25` | 2.5 (strong asymmetry) | (8, 25) |
| `cs1_mu25_k8_k200.yaml` | `mu25_k8_k200` | 2.5 | (8, 200) |
| `cs1_mu25_k10_k10.yaml` | `mu25_k10_k10` | 2.5 | (10, 10) |
| `cs1_mu25_k20_k20.yaml` | `mu25_k20_k20` | 2.5 | (20, 20) |
| `cs1_mu25_no_slow.yaml` | `mu25_no_slow` | 2.5 | (500, 500) , slowdown disabled |

### CS2 , N-Model (5 scenarios, 1:1 with the original `SCENARIOS` dict)

| File | Original key | Regime | Horizon |
| --- | --- | --- | --- |
| `cs2_setting1_normal.yaml` | `setting1_normal` | high-load stationary (lambdas=(0.95, 0.8)) | 5000 |
| `cs2_setting1_slowdown.yaml` | `setting1_slowdown` | high-load with arrival regime shift | 1500 |
| `cs2_stationary.yaml` | `setting2_normal` | moderate-load stationary (lambdas=(0.9, 0.8)) | 5000 |
| `cs2_setting2_normal_T1500.yaml` | `setting2_normal_T1500` | same as setting2_normal but T=1500 (algo-comparison sweep) | 1500 |
| `cs2_surge.yaml` | `setting2_slowdown` | moderate-load with mu_21 service-rate surge | 1500 |

## `hyperparam_sweeps/`

### Full-fidelity ports of the original sweep registries

| File | Source | # named configs |
| --- | --- | --- |
| `cs1_all_sweep_configs.yaml` | original CS1 `SWEEP_CONFIGS` + `SWEEP_CONFIGS_V2` | **56** |
| `cs2_all_sweep_configs.yaml` | original CS2 `SWEEP_CONFIGS_SET_A` | **34** |

Each YAML has the structure:

```yaml
description: ...
configs:
  baseline:                   # <- the named-config key (was a key in SWEEP_CONFIGS)
    total_updates: 1000
    ent_coef: 0.0             # <- override fields only; unset fields take the
    eval_every: 20            #    PPOConfig dataclass default from
    ent_coef_final: 0.0       #    or_benchmark.<cs>.training_ppo.PPOConfig
  scale_10:
    obs_scale: 10.0
    total_updates: 1000
    ...
```

Round-trip verified: rebuilding each PPOConfig from these YAMLs reproduces the original `PPOConfig` instance byte-for-byte (56/56 CS1, 34/34 CS2).

### Paper-figure sweep stubs (shorter, factorial-axis schema)

| File | Description |
| --- | --- |
| `cs1_ppo_grid_12.yaml` | 3 x 2 x 2 over (lr, clip, batch). Feeds the 12 x 5 heatmap. |
| `cs1_ppo_curves_A_E.yaml` | A-E named configs for the single-instance curves. |
| `cs1_ppo_activation_stability.yaml` | ReLU vs Tanh. |
| `cs1_ppo_no_mask_no_workcons.yaml` | Masking ablation. |
| `cs1_reinforce.yaml` | REINFORCE (with batch baseline). |
| `cs1_reinforce_nobaseline.yaml` | REINFORCE (no baseline). |
| `cs2_ppo_T5000.yaml` | CS2 PPO at T=5000 (algorithm-families). |
| `cs2_ppo_T1500.yaml` | CS2 PPO at T=1500. |
| `cs2_ppo_no_mask_no_workcons.yaml` | CS2 masking ablation. |
| `cs2_reinforce_T5000.yaml` | CS2 REINFORCE (both variants via `--baseline`). |
| `cs2_reinforce_T1500.yaml` | CS2 REINFORCE at T=1500. |
| `cs2_pathwise.yaml` | Pathwise sweep (via QueueTorch). |

These describe figure-specific sweeps as factorial axes + commons; the full named-config registry above is the canonical 1:1 port.

## `final_configs/`

The **exact single config** used to produce each website figure. Loaded by the `ppo_single_*.sh` shell scripts.

| File | Feeds which website figure |
| --- | --- |
| `cs1_policy_classical.yaml` | `cs1_no_slow_policy.png` |
| `cs1_policy_asymmetric.yaml` | `cs1_k8_k25_policy.png` |
| `cs1_policy_symmetric.yaml` | `cs1_k10_k10_policy.png` |
| `cs2_policy_stationary.yaml` | `cs2_normal_ppo.png` (the DP-optimal panel `cs2_normal_dp.png` is produced by `dp_baseline.sh`, not by this PPO config) |
| `cs2_policy_surge.yaml` | `cs2_surge_ppo.png` |
