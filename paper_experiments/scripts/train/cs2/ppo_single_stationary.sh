#!/usr/bin/env bash
# CS2 PPO single config used to produce the stationary N-model policy panel.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

CONFIG="$CONFIGS_DIR/final_configs/cs2_policy_stationary.yaml"
log_step "Reproducing the stationary N-model policy panel from $CONFIG"
run_single "$CONFIG" or_benchmark.cs2.experiment_ppo_work_cons "single_stationary"
log_step "Done. Output under \$OR_BENCH_OUTPUT_ROOT/cs2/single_stationary/ (or ./runs/cs2/single_stationary/)"
