#!/usr/bin/env bash
# CS1 REINFORCE (with batch-mean baseline) sweep.
# 3 × 3 inline factorial over (lr, batch_episodes); hidden=64, activation=relu.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV="$CONFIGS_DIR/networks/cs1_slowdown_symmetric.yaml"
LRS=(1.0e-5 1.0e-4 5.0e-4)
BATCHES=(10 50 100)

total=$(( ${#LRS[@]} * ${#BATCHES[@]} ))
log_step "Launching CS1 REINFORCE (with-baseline) sweep: $total jobs on cs1_slowdown_symmetric."

job_idx=0
for lr in "${LRS[@]}"; do
  for bs in "${BATCHES[@]}"; do
    _throttle "$MAX_PARALLEL"
    label="reinforce_baseline/lr${lr}_bs${bs}"
    run_inline_async "$ENV" \
      or_benchmark.cs1.experiment_reinforce_baseline \
      "$label" "$job_idx" -- \
      --lr "$lr" --batch-episodes "$bs" --hidden 64 --activation relu
    job_idx=$(( job_idx + 1 ))
  done
done
wait
log_step "All $total jobs complete."
