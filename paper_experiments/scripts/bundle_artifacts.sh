#!/usr/bin/env bash
# Build the tight CS1 + CS2 result tarballs for upload to GitHub Releases.
#
# Reads from an OR_benchmark/ checkout (internal upstream); copies just the
# files the analysis pipeline reads (results.json + model_final.pt +
# model_best.pt) into a staging tree mirroring the layout expected by
# paper_experiments/plotting_and_analysis/_data_root.py:
#
#   <bundle>/cs1/results/sweep_results_*/<config>/results.json
#                                                 model_final.pt
#                                                 model_best.pt
#   <bundle>/cs2/results/results_cs2_*/[<algo>/]<config>/results.json
#                                                        model_final.pt
#                                                        model_best.pt
#
# Then tar+gzips each side into cs{1,2}-results-v1.tar.gz and prints sha256.
#
# Usage:  bash bundle_artifacts.sh <or_benchmark_root>   [output_dir]
#   or_benchmark_root: path to the upstream OR_benchmark/ checkout (must
#     contain Case-study-1/ and Case-study-2/).
#   output_dir: where to write the tarballs (default: $REPO_ROOT/../release_artifacts/).

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <or_benchmark_root> [output_dir]" >&2
  exit 1
fi

ORB="$(cd "$1" && pwd)"
OUT_DIR="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/release_artifacts}"
STAGE_DIR="${OUT_DIR}/stage"

mkdir -p "$OUT_DIR" "$STAGE_DIR"
rm -rf "$STAGE_DIR"/*

# ---------------------------------------------------------------------------
# CS1: 6 sweep dirs under Case-study-1/
# ---------------------------------------------------------------------------
CS1_SRC="$ORB/Case-study-1"
CS1_SWEEPS=(
  sweep_results_respective_slow_mu21_k8_k25
  sweep_results_respective_slow_mu21_k8_k200
  sweep_results_respective_slow_mu21_k10_k10
  sweep_results_respective_slow_mu21_k20_k20
  sweep_results_respective_slow_mu21_no_slow
  sweep_results_no_mask_no_workcons_mu21_k10_k10
)

echo "[CS1] Staging from $CS1_SRC"
for sweep in "${CS1_SWEEPS[@]}"; do
  src="$CS1_SRC/$sweep"
  if [[ ! -d "$src" ]]; then
    echo "  SKIP  $sweep (not found)"
    continue
  fi
  dst="$STAGE_DIR/cs1/results/$sweep"
  mkdir -p "$dst"
  # rsync only the 3 essential files at any nesting depth.
  rsync -a --prune-empty-dirs \
        --include='*/' \
        --include='results.json' \
        --include='model_final.pt' \
        --include='model_best.pt' \
        --exclude='*' \
        "$src/" "$dst/"
  n=$(find "$dst" -name 'results.json' | wc -l)
  size=$(du -sh "$dst" | cut -f1)
  echo "  OK    $sweep   ($n configs, $size)"
done

# ---------------------------------------------------------------------------
# CS2: 6 result dirs under Case-study-2/
# ---------------------------------------------------------------------------
CS2_SRC="$ORB/Case-study-2"
CS2_RESULTS=(
  results_cs2_setting2_normal_lam0.90-0.80_mu1-1-1_T5000
  results_cs2_setting2_normal_T5000_algo_compare
  results_cs2_setting2_slowdown_lam0.90-0.80_mu21_to0.4_in0.35-0.70_T1500
  results_cs2_setting2_normal_T1500_algo_compare
  results_cs2_setting2_normal_T1500_ppo_setA_sweep
  results_cs2_setting2_normal_T1500_ppo_no_mask_no_workcons
)

echo ""
echo "[CS2] Staging from $CS2_SRC"
for sweep in "${CS2_RESULTS[@]}"; do
  src="$CS2_SRC/$sweep"
  if [[ ! -d "$src" ]]; then
    echo "  SKIP  $sweep (not found)"
    continue
  fi
  dst="$STAGE_DIR/cs2/results/$sweep"
  mkdir -p "$dst"
  rsync -a --prune-empty-dirs \
        --include='*/' \
        --include='results.json' \
        --include='model_final.pt' \
        --include='model_best.pt' \
        --exclude='*' \
        "$src/" "$dst/"
  n=$(find "$dst" -name 'results.json' | wc -l)
  size=$(du -sh "$dst" | cut -f1)
  echo "  OK    $sweep   ($n configs, $size)"
done

# ---------------------------------------------------------------------------
# Tar + sha256
# ---------------------------------------------------------------------------
echo ""
echo "[tar] Building cs1-results-v1.tar.gz"
(cd "$STAGE_DIR" && tar -czf "$OUT_DIR/cs1-results-v1.tar.gz" cs1)

echo "[tar] Building cs2-results-v1.tar.gz"
(cd "$STAGE_DIR" && tar -czf "$OUT_DIR/cs2-results-v1.tar.gz" cs2)

echo ""
echo "=== Output ==="
ls -lh "$OUT_DIR"/cs{1,2}-results-v1.tar.gz
echo ""
echo "=== sha256 ==="
sha256sum "$OUT_DIR"/cs1-results-v1.tar.gz "$OUT_DIR"/cs2-results-v1.tar.gz
