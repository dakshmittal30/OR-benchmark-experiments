#!/usr/bin/env bash
# Shared helpers for paper_experiments shell scripts.
# Source this from each script:    source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

set -euo pipefail

# Repository root, regardless of where the caller cd'd to.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="$REPO_ROOT/scripts"
CONFIGS_DIR="$REPO_ROOT/configs"
RUNS_DIR="${OR_BENCH_OUTPUT_ROOT:-$REPO_ROOT/../runs}"

# Round-robin GPU assignment. Pass a job index; returns a GPU id in 0..NUM_GPUS-1,
# or empty string when no GPUs are available (CPU fallback).
NUM_GPUS="${NUM_GPUS:-$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)}"
gpu_pick() {
  local idx="$1"
  if [[ "$NUM_GPUS" -le 0 ]]; then
    echo ""
  else
    echo $(( idx % NUM_GPUS ))
  fi
}

# Max concurrent jobs: one per GPU, or 1 if no GPUs (sequential CPU run).
MAX_PARALLEL=$(( NUM_GPUS > 0 ? NUM_GPUS : 1 ))

# Stall until fewer than $1 background jobs are running.
_throttle() {
  local max="$1"
  while (( $(jobs -rp | wc -l) >= max )); do
    sleep 1
  done
}

log_step() {
  printf "\n[%s] %s\n" "$(date +'%H:%M:%S')" "$*" >&2
}

# Convenience: ensure conda env + or_benchmark installed.
sanity_check() {
  python3 - <<'PY' || { echo "ERROR: or_benchmark not installed. Run: pip install -e ." >&2; exit 1; }
import or_benchmark  # noqa: F401
PY
}

# ===========================================================================
# Helpers for invoking the trainers
# ===========================================================================

# Run a single config from the final_configs/ schema (the wrapped YAML that
# has `network_config:` + `ppo_config:` blocks). Synchronous.
#
# Usage: run_single FINAL_CONFIG_YAML MODULE LABEL
run_single() {
  local final_yaml="$1" module="$2" label="$3"
  local env_name ppo_tmp
  env_name=$(python3 -c "import yaml; print(yaml.safe_load(open('$final_yaml'))['network_config'])")
  ppo_tmp=$(mktemp)
  python3 -c "
import yaml
d = yaml.safe_load(open('$final_yaml'))
ppo = d.get('ppo_config') or {}
remap = {'hidden_size': 'hidden', 'gae_lambda': 'lam', 'ent_coef_initial': 'ent_coef'}
ppo = {remap.get(k, k): v for k, v in ppo.items() if k != 'horizon'}
open('$ppo_tmp', 'w').write(yaml.safe_dump(ppo))
"
  log_step "  run_single  module=$module  label=$label  env=$env_name"
  python -m "$module" \
    --env-cfg-yaml "$CONFIGS_DIR/networks/${env_name}.yaml" \
    --ppo-cfg-yaml "$ppo_tmp" \
    --label "$label"
  rm -f "$ppo_tmp"
}

# Run one (env, named-config) pair from a SWEEP_YAML that uses the
# `configs:` named-dict schema (cs{1,2}_all_sweep_configs.yaml). Backgrounds
# the job; caller must `wait` after submission and is responsible for
# throttling via _throttle.
#
# Usage:
#   run_named_async SWEEP_YAML CFG_NAME ENV_YAML MODULE LABEL [CFG_FLAG] [JOB_IDX]
#     CFG_FLAG defaults to --ppo-cfg-yaml; use --reinforce-cfg-yaml for REINFORCE.
#     JOB_IDX defaults to 0; used by gpu_pick for round-robin GPU assignment.
run_named_async() {
  local sweep_yaml="$1" cfg_name="$2" env_yaml="$3" module="$4" label="$5"
  local cfg_flag="${6:---ppo-cfg-yaml}" job_idx="${7:-0}"
  local tmp gpu prefix
  tmp=$(mktemp)
  python3 -c "
import yaml
d = yaml.safe_load(open('$sweep_yaml'))
o = (d['configs'].get('$cfg_name') or {})
open('$tmp', 'w').write(yaml.safe_dump(o))
"
  gpu=$(gpu_pick "$job_idx")
  prefix=""
  [[ -n "$gpu" ]] && prefix="CUDA_VISIBLE_DEVICES=$gpu"
  log_step "  [job $job_idx, gpu=${gpu:-cpu}] $cfg_name @ $(basename "$env_yaml")"
  (
    eval "$prefix python -m '$module' --env-cfg-yaml '$env_yaml' '$cfg_flag' '$tmp' --label '$label'"
    rm -f "$tmp"
  ) &
}

# Run a single (env, kwargs) pair via individual --<field> CLI flags (rather
# than a config YAML). Backgrounds the job. Used by REINFORCE / no-mask
# scripts that inline their factorial sweeps in bash.
#
# Usage:
#   run_inline_async ENV_YAML MODULE LABEL JOB_IDX -- --flag1 val1 --flag2 val2 ...
#     (The `--` separator is optional but helps readability.)
run_inline_async() {
  local env_yaml="$1" module="$2" label="$3" job_idx="$4"
  shift 4
  [[ "${1:-}" == "--" ]] && shift
  local gpu prefix
  gpu=$(gpu_pick "$job_idx")
  prefix=""
  [[ -n "$gpu" ]] && prefix="CUDA_VISIBLE_DEVICES=$gpu"
  log_step "  [job $job_idx, gpu=${gpu:-cpu}] $label @ $(basename "$env_yaml")"
  (
    eval "$prefix python -m '$module' --env-cfg-yaml '$env_yaml' --label '$label' $*"
  ) &
}
