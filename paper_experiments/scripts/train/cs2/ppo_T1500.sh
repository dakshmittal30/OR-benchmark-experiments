#!/usr/bin/env bash
# CS2 PPO at T=1500 on the T=1500 stationary instance (setting2_normal_T1500).
# Used for surge + algorithm-comparison comparisons at the shorter horizon.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

SWEEP="$CONFIGS_DIR/hyperparam_sweeps/cs2_all_sweep_configs.yaml"
ENV="$CONFIGS_DIR/networks/cs2_setting2_normal_T1500.yaml"
CONFIGS=(setA_anchor setA_lower_pi_lr setA_clip_010 setA_clip_0125
         setA_epochs_1 setA_batch_175 setA_batch_200
         setA_conservative setA_with_ent)

log_step "Launching CS2 PPO T=1500 sweep: ${#CONFIGS[@]} jobs, max-parallel=$MAX_PARALLEL."

job_idx=0
for cfg in "${CONFIGS[@]}"; do
  _throttle "$MAX_PARALLEL"
  run_named_async "$SWEEP" "$cfg" "$ENV" \
    or_benchmark.cs2.experiment_ppo_work_cons \
    "ppo_T1500/${cfg}" --ppo-cfg-yaml "$job_idx"
  job_idx=$(( job_idx + 1 ))
done
wait
log_step "All ${#CONFIGS[@]} jobs complete."
