#!/usr/bin/env bash
# Quickstart: solve the DP optimum for the stationary system, then evaluate
# the resulting policy under Monte Carlo on the env (stationary or surge).
#
# Outputs land under <OR_BENCH_OUTPUT_ROOT or ./runs>/cs2/example_dp/.
#
# To evaluate the DP-derived policy under surge instead of stationary, swap
# env_stationary.yaml -> env_surge.yaml. The DP solver always operates on
# the stationary (base) lambdas / service_rates inside the cfg.

set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

python -m or_benchmark.cs2.dp_baseline \
  --env-cfg-yaml "$DIR/env_stationary.yaml" \
  --max-q 100 \
  --threshold 5 \
  --eval-episodes 100 \
  --label example_dp
