#!/usr/bin/env bash
# CS1 PPO single config used to produce the classical-regime policy heatmap on the website.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

CONFIG="$CONFIGS_DIR/final_configs/cs1_policy_classical.yaml"
log_step "Reproducing the classical CS1 policy heatmap from $CONFIG"
run_single "$CONFIG" or_benchmark.cs1.experiment_ppo_work_cons "single_classical"
log_step "Done. Output under \$OR_BENCH_OUTPUT_ROOT/cs1/single_classical/ (or ./runs/cs1/single_classical/)"
