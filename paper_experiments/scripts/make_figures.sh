#!/usr/bin/env bash
# Regenerate every figure shown on the companion website.
#
# Each analysis script writes exactly ONE website-named PNG+PDF directly under
# paper_experiments/figures/, matching the asset names in
# OR-benchmark-website/assets/figures/ 1:1. Two of the scripts
# (cross_instance_robustness and hyperparam_grid_12) produce CSV data instead
# of PNGs because the website renders those experiments via interactive
# widgets, not static images; their output lands under figures/data/.
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
sanity_check
log_step "Regenerating website figures from artifacts in $REPO_ROOT/artifacts/ ..."

ANALYSIS_PKG=paper_experiments.plotting_and_analysis

# Static-PNG scripts (each produces ONE figure used by the website).
STATIC_SCRIPTS=(
  two_class_queue_policies        # cs1_no_slow_policy, cs1_k8_k25_policy, cs1_k10_k10_policy
  n_model_policies                # cs2_normal_dp, cs2_normal_ppo, cs2_surge_ppo
  algorithm_families              # algo_compare
  hyperparam_curves_A_E           # hyperparam_curves
  hyperparam_activation_stability # relu_vs_tanh
  policy_class_restriction        # masking
)

# CSV-only scripts (feed the website's interactive widgets, no static PNG).
DATA_SCRIPTS=(
  cross_instance_robustness       # cs1_transfer.csv (5x5 transfer matrix)
  hyperparam_grid_12              # cs1_hp_grid_costs.csv (12x5 heatmap data)
)

for s in "${STATIC_SCRIPTS[@]}" "${DATA_SCRIPTS[@]}"; do
  log_step "  python -m ${ANALYSIS_PKG}.${s}"
  if ! python -m "${ANALYSIS_PKG}.${s}"; then
    echo "FAILED: ${s}" >&2
  fi
done

log_step "Done. Figures at $REPO_ROOT/figures/"
