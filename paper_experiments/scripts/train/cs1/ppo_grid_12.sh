#!/usr/bin/env bash
# CS1 PPO: 12-config hyperparameter grid × 5 instances (60 jobs total).
# Reproduces the data feeding the website's 12×5 heatmap.
# Wall-time: ~11-41 h per config depending on batch size; expect days on 8 GPUs.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

SWEEP="$CONFIGS_DIR/hyperparam_sweeps/cs1_all_sweep_configs.yaml"
ENVS=(cs1_no_slow cs1_slowdown_asymmetric cs1_slowdown_symmetric cs1_slowdown_k20_20 cs1_slowdown_k8_200)
CONFIGS=(hp_grid_01 hp_grid_02 hp_grid_03 hp_grid_04 hp_grid_05 hp_grid_06
         hp_grid_07 hp_grid_08 hp_grid_09 hp_grid_10 hp_grid_11 hp_grid_12)

total=$(( ${#ENVS[@]} * ${#CONFIGS[@]} ))
log_step "Launching CS1 12-config × 5-instance grid: $total jobs, max-parallel=$MAX_PARALLEL."

job_idx=0
for env in "${ENVS[@]}"; do
  for cfg in "${CONFIGS[@]}"; do
    _throttle "$MAX_PARALLEL"
    run_named_async "$SWEEP" "$cfg" "$CONFIGS_DIR/networks/${env}.yaml" \
      or_benchmark.cs1.experiment_ppo_work_cons \
      "grid_12/${env}/${cfg}" --ppo-cfg-yaml "$job_idx"
    job_idx=$(( job_idx + 1 ))
  done
done
wait
log_step "All $total jobs complete."
