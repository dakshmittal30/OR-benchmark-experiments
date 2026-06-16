#!/usr/bin/env bash
# CS2 PPO at T=5000 on the stationary N-Model.
# Feeds the algorithm-families figure. Runs the 9 anchor + clip/lr/epochs
# variants from cs2_all_sweep_configs.yaml (a representative subset of the
# 34 setA_* configs in the original sweep).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

SWEEP="$CONFIGS_DIR/hyperparam_sweeps/cs2_all_sweep_configs.yaml"
ENV="$CONFIGS_DIR/networks/cs2_stationary.yaml"
CONFIGS=(setA_anchor setA_lower_pi_lr setA_clip_010 setA_clip_0125
         setA_epochs_1 setA_batch_175 setA_batch_200
         setA_conservative setA_with_ent)

log_step "Launching CS2 PPO T=5000 sweep: ${#CONFIGS[@]} jobs on cs2_stationary, max-parallel=$MAX_PARALLEL."

job_idx=0
for cfg in "${CONFIGS[@]}"; do
  _throttle "$MAX_PARALLEL"
  run_named_async "$SWEEP" "$cfg" "$ENV" \
    or_benchmark.cs2.experiment_ppo_work_cons \
    "ppo_T5000/${cfg}" --ppo-cfg-yaml "$job_idx"
  job_idx=$(( job_idx + 1 ))
done
wait
log_step "All ${#CONFIGS[@]} jobs complete."
