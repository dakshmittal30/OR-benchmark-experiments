#!/usr/bin/env bash
# Quickstart: run PPO (work-conserving) on the stationary example env.
#
# Outputs land under <OR_BENCH_OUTPUT_ROOT or ./runs>/cs2/example_ppo/.
# To use the surge env, swap env_stationary.yaml -> env_surge.yaml.
# For the no-mask / no-work-conservation ablation, swap the module to
# `or_benchmark.cs2.experiment_ppo_no_work_cons`.

set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

python -m or_benchmark.cs2.experiment_ppo_work_cons \
  --env-cfg-yaml "$DIR/env_stationary.yaml" \
  --ppo-cfg-yaml "$DIR/ppo_config.yaml" \
  --label example_ppo
