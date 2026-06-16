#!/usr/bin/env bash
# Quickstart: run PPO (work-conserving variant) on the example env.
#
# Outputs land under <OR_BENCH_OUTPUT_ROOT or ./runs>/cs1/example_ppo/.
# To run the no-mask / no-work-conservation variant, swap the module name to
# `or_benchmark.cs1.experiment_ppo_no_work_cons`.

set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

python -m or_benchmark.cs1.experiment_ppo_work_cons \
  --env-cfg-yaml "$DIR/env.yaml" \
  --ppo-cfg-yaml "$DIR/ppo_config.yaml" \
  --label example_ppo
