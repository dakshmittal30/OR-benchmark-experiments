#!/usr/bin/env bash
# Download the larger result tarballs from GitHub Releases into artifacts/.
# Without these, only the small in-repo artifacts are available; that's enough
# for the policy-panel figures and DP-baseline ones, but the full sweep
# figures expect the bundles below.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

RELEASE_TAG="${OR_BENCH_RELEASE_TAG:-v0.1.0}"
RELEASE_REPO="${OR_BENCH_RELEASE_REPO:-namkoong-lab/OR-benchmark-experiments}"
BASE_URL="https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}"

cd "$REPO_ROOT/artifacts"

fetch_and_verify() {
  local name="$1" sha256="$2"
  log_step "Fetching $name ..."
  curl -fSL -o "$name" "$BASE_URL/$name"
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$sha256  $name" | sha256sum -c -
  fi
  tar -xzf "$name"
  rm "$name"
}

fetch_and_verify cs1-results-v1.tar.gz  88c4772cef2c432140c28319eddf4fa0eff3cc3b1ff58379f3c725cc6d853059
fetch_and_verify cs2-results-v1.tar.gz  81eb2c68677e41c7d8f632995b61b25e04009cb5405007245de09acbcefb3807

log_step "Done. Unpacked into artifacts/cs{1,2}/results/."
