#!/usr/bin/env bash
# CS2 pathwise gradient (QueueTorch). Stationary regime only.
#
# Default invocation reproduces the pathwise curve in the website's
# algo_compare figure: env=cs2_setting2_normal, model = the PPO-matched
# architecture at lr=1e-3, env_temp=0.10, batch=1 (the constant
# FORCED_QTORCH_CONFIG referenced by
# paper_experiments/plotting_and_analysis/algorithm_families.py).
#
# Pass extra CLI args (e.g. -e ... -m ...) to override and run an
# arbitrary QueueTorch sweep config instead.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

ENV_CFG="cs2_setting2_normal.yaml"
MODEL_CFG="sweep_cs2_matched/ppg_softmax_matched_lr1e3_t010_b1.yaml"

if [[ $# -eq 0 ]]; then
  log_step "Reproducing the website's algo_compare pathwise curve."
  log_step "  env   = $ENV_CFG"
  log_step "  model = $MODEL_CFG"
  python -m or_benchmark.cs2.experiment_pathwise -e "$ENV_CFG" -m "$MODEL_CFG"
else
  log_step "Forwarding custom args to QueueTorch: $*"
  python -m or_benchmark.cs2.experiment_pathwise "$@"
fi
log_step "Done. Output JSONs land at external/QueueTorch/loss/."
