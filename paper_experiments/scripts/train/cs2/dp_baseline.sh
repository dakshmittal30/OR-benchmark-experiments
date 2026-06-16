#!/usr/bin/env bash
# CS2 DP optimum + MC evaluation. CPU only, minutes.
# Runs the DP solver on the stationary env, then evaluates the resulting
# policy via Monte-Carlo simulation under stationary AND surge regimes.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

log_step "Solving DP + MC eval on cs2_stationary."
python -m or_benchmark.cs2.dp_baseline \
  --env-cfg-yaml "$CONFIGS_DIR/networks/cs2_stationary.yaml" \
  --max-q 200 --threshold 5 --eval-episodes 200 \
  --label "dp_stationary"

log_step "Solving DP + MC eval on cs2_surge (DP uses base rates; eval picks up the surge profile)."
python -m or_benchmark.cs2.dp_baseline \
  --env-cfg-yaml "$CONFIGS_DIR/networks/cs2_surge.yaml" \
  --max-q 200 --threshold 5 --eval-episodes 200 \
  --label "dp_surge"

log_step "Done. Outputs under \$OR_BENCH_OUTPUT_ROOT/cs2/dp_{stationary,surge}/"
