#!/usr/bin/env bash
# CS1 PPO: no-mask, no-work-conservation ablation (for the masking figure).
# 2 × 2 inline factorial over (lr_policy, clip_ratio); activation=relu, episodes_per_batch=50.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV="$CONFIGS_DIR/networks/cs1_slowdown_symmetric.yaml"
LRS=(1.0e-4 5.0e-4)
CLIPS=(0.10 0.20)

total=$(( ${#LRS[@]} * ${#CLIPS[@]} ))
log_step "Launching CS1 no-mask-no-workcons ablation: $total jobs on cs1_slowdown_symmetric."

job_idx=0
for lr in "${LRS[@]}"; do
  for clip in "${CLIPS[@]}"; do
    _throttle "$MAX_PARALLEL"
    label="no_mask_no_workcons/lr${lr}_clip${clip}"
    run_inline_async "$ENV" \
      or_benchmark.cs1.experiment_ppo_no_work_cons \
      "$label" "$job_idx" -- \
      --lr-policy "$lr" --clip-ratio "$clip" \
      --episodes-per-batch 50 --activation relu
    job_idx=$(( job_idx + 1 ))
  done
done
wait
log_step "All $total jobs complete."
