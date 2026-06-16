#!/usr/bin/env bash
# Quickstart: run pathwise-gradient (QueueTorch) on the stationary N-Model.
#
# Pathwise gradient is **stationary-only** — the differentiable simulator
# does not support time-inhomogeneous (surge) regimes.
#
# Unlike the other CS2 examples in this directory (ppo_run.sh, dp_run.sh,
# reinforce_run.sh), pathwise cannot use local *.yaml configs: QueueTorch's
# train_policy.py hardcodes its config lookup to its own ./configs/env/ and
# ./configs/model/ trees. The defaults below point at QueueTorch's bundled
# stationary N-Model + softmax-policy configs.
#
# To reproduce the website's algo_compare figure with the exact paper config
# instead, use:
#     paper_experiments/scripts/train/cs2/pathwise.sh
#
# Pass extra CLI args (e.g. -e ... -m ...) to override.

set -euo pipefail

ENV_CFG="n_model.yaml"
MODEL_CFG="ppg_softmax.yaml"

if [[ $# -eq 0 ]]; then
  echo "Running pathwise demo: env=$ENV_CFG  model=$MODEL_CFG" >&2
  python -m or_benchmark.cs2.experiment_pathwise -e "$ENV_CFG" -m "$MODEL_CFG"
else
  python -m or_benchmark.cs2.experiment_pathwise "$@"
fi
