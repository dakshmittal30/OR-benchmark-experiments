#!/usr/bin/env bash
# CS2 REINFORCE at T=5000. Inline factorial over (lr, with/without baseline).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV="$CONFIGS_DIR/networks/cs2_stationary.yaml"
LRS=(1.0e-4 3.0e-4)

# 2 lrs × 2 baseline modes = 4 jobs
total=$(( ${#LRS[@]} * 2 ))
log_step "Launching CS2 REINFORCE T=5000 sweep: $total jobs."

job_idx=0
for lr in "${LRS[@]}"; do
  for mode in baseline nobaseline; do
    _throttle "$MAX_PARALLEL"
    if [[ "$mode" == "baseline" ]]; then
      module="or_benchmark.cs2.experiment_reinforce_baseline"
    else
      module="or_benchmark.cs2.experiment_reinforce_nobaseline"
    fi
    label="reinforce_${mode}_T5000/lr${lr}"
    run_inline_async "$ENV" "$module" "$label" "$job_idx" -- \
      --lr "$lr" --hidden 64 --activation relu
    job_idx=$(( job_idx + 1 ))
  done
done
wait
log_step "All $total jobs complete."
