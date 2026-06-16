#!/usr/bin/env bash
# Quickstart: run REINFORCE (with batch-mean baseline) on the example env.
#
# Outputs land under <OR_BENCH_OUTPUT_ROOT or ./runs>/cs1/example_reinforce/.
# To run the no-baseline variant, swap the module name to
# `or_benchmark.cs1.experiment_reinforce_nobaseline`.

set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

python -m or_benchmark.cs1.experiment_reinforce_baseline \
  --env-cfg-yaml "$DIR/env.yaml" \
  --reinforce-cfg-yaml "$DIR/reinforce_config.yaml" \
  --label example_reinforce
