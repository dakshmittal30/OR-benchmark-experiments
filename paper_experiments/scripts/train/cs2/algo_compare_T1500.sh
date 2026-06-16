#!/usr/bin/env bash
# CS2 algorithm comparison at T=1500: PPO + REINFORCE (both variants) + pathwise
# all on the same env (setting2_normal_T1500). Sequential: each algorithm
# launches its own sweep script and waits.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_lib.sh"
sanity_check

DIR="$(dirname "${BASH_SOURCE[0]}")"

log_step "[1/4] CS2 PPO T=1500 sweep"
bash "$DIR/ppo_T1500.sh"

log_step "[2/4] CS2 REINFORCE (with baseline) T=1500"
bash "$DIR/reinforce_T1500.sh"

log_step "[3/4] CS2 pathwise (QueueTorch, stationary only , T=1500)"
bash "$DIR/pathwise.sh" --T 1500 || log_step "  pathwise step skipped or failed (QueueTorch may need explicit flags)"

log_step "[4/4] CS2 DP baseline (CPU)"
bash "$DIR/dp_baseline.sh"

log_step "All algo-comparison sub-sweeps complete."
