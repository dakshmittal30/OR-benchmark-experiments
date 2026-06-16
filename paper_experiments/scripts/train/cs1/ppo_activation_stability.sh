#!/usr/bin/env bash
# CS1 PPO: ReLU vs Tanh activation comparison across CS1 instances.
# Tanh baseline + 5 ReLU variants on the symmetric-tight slowdown instance.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

SWEEP="$CONFIGS_DIR/hyperparam_sweeps/cs1_all_sweep_configs.yaml"
ENV="$CONFIGS_DIR/networks/cs1_slowdown_symmetric.yaml"
CONFIGS=(baseline relu_raw relu_scaled relu_no_kl relu_joint_value relu_h64)

log_step "Launching CS1 activation-stability sweep on cs1_slowdown_symmetric: ${#CONFIGS[@]} jobs, max-parallel=$MAX_PARALLEL."

job_idx=0
for cfg in "${CONFIGS[@]}"; do
  _throttle "$MAX_PARALLEL"
  run_named_async "$SWEEP" "$cfg" "$ENV" \
    or_benchmark.cs1.experiment_ppo_work_cons \
    "activation_stability/${cfg}" --ppo-cfg-yaml "$job_idx"
  job_idx=$(( job_idx + 1 ))
done
wait
log_step "All ${#CONFIGS[@]} jobs complete."
