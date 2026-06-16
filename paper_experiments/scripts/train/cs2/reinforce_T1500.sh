#!/usr/bin/env bash
# CS2 REINFORCE at T=1500. Inline factorial over (lr, with/without baseline).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV="$CONFIGS_DIR/networks/cs2_setting2_normal_T1500.yaml"
LRS=(1.0e-4 3.0e-4)

total=$(( ${#LRS[@]} * 2 ))
log_step "Launching CS2 REINFORCE T=1500 sweep: $total jobs."

job_idx=0
for lr in "${LRS[@]}"; do
  for mode in baseline nobaseline; do
    _throttle "$MAX_PARALLEL"
    if [[ "$mode" == "baseline" ]]; then
      module="or_benchmark.cs2.experiment_reinforce_baseline"
    else
      module="or_benchmark.cs2.experiment_reinforce_nobaseline"
    fi
    label="reinforce_${mode}_T1500/lr${lr}"
    run_inline_async "$ENV" "$module" "$label" "$job_idx" -- \
      --lr "$lr" --hidden 64 --activation relu
    job_idx=$(( job_idx + 1 ))
  done
done
wait
log_step "All $total jobs complete."
