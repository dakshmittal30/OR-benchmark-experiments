#!/usr/bin/env bash
# CS1 PPO single config used to produce the symmetric-regime policy heatmap on the website.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

CONFIG="$CONFIGS_DIR/final_configs/cs1_policy_symmetric.yaml"
log_step "Reproducing the symmetric CS1 policy heatmap from $CONFIG"
run_single "$CONFIG" or_benchmark.cs1.experiment_ppo_work_cons "single_symmetric"
log_step "Done. Output under \$OR_BENCH_OUTPUT_ROOT/cs1/single_symmetric/ (or ./runs/cs1/single_symmetric/)"
