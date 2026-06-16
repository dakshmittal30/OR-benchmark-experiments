#!/usr/bin/env bash
# Quickstart: run REINFORCE (with batch-mean baseline) on the stationary
# example env.
#
# Outputs land under <OR_BENCH_OUTPUT_ROOT or ./runs>/cs2/example_reinforce/.
# For the no-baseline variant, swap the module to
# `or_benchmark.cs2.experiment_reinforce_nobaseline`.

set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

python -m or_benchmark.cs2.experiment_reinforce_baseline \
  --env-cfg-yaml "$DIR/env_stationary.yaml" \
  --reinforce-cfg-yaml "$DIR/reinforce_config.yaml" \
  --label example_reinforce
