#!/usr/bin/env bash
# CS1 PPO: 5 named configs (A-E) on the symmetric-tight slowdown instance.
# A = relu_clip_decay, B = hidden_128, C = baseline, D = epochs_1, E = small_batch.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

SWEEP="$CONFIGS_DIR/hyperparam_sweeps/cs1_all_sweep_configs.yaml"
ENV="$CONFIGS_DIR/networks/cs1_slowdown_symmetric.yaml"
CONFIGS=(relu_clip_decay hidden_128 baseline epochs_1 small_batch)

log_step "Launching CS1 A-E curves on cs1_slowdown_symmetric: ${#CONFIGS[@]} jobs, max-parallel=$MAX_PARALLEL."

job_idx=0
for cfg in "${CONFIGS[@]}"; do
  _throttle "$MAX_PARALLEL"
  run_named_async "$SWEEP" "$cfg" "$ENV" \
    or_benchmark.cs1.experiment_ppo_work_cons \
    "curves_A_E/${cfg}" --ppo-cfg-yaml "$job_idx"
  job_idx=$(( job_idx + 1 ))
done
wait
log_step "All ${#CONFIGS[@]} jobs complete."
