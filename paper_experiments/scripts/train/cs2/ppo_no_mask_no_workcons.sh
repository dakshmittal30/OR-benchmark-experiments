#!/usr/bin/env bash
# CS2 PPO no-mask / no-work-conservation ablation.
# 2 inline configs (sweep over lr_policy), activation=relu.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV="$CONFIGS_DIR/networks/cs2_stationary.yaml"
LRS=(1.0e-4 3.0e-4)

total=${#LRS[@]}
log_step "Launching CS2 no-mask-no-workcons ablation: $total jobs on cs2_stationary."

job_idx=0
for lr in "${LRS[@]}"; do
  _throttle "$MAX_PARALLEL"
  label="no_mask_no_workcons/lr${lr}"
  run_inline_async "$ENV" \
    or_benchmark.cs2.experiment_ppo_no_work_cons \
    "$label" "$job_idx" -- \
    --lr-policy "$lr" --activation relu
  job_idx=$(( job_idx + 1 ))
done
wait
log_step "All $total jobs complete."
