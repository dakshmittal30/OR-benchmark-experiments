"""Thin wrapper around the QueueTorch pathwise-gradient trainer for CS2.

The pathwise gradient is implemented in the vendored QueueTorch dependency
(see ``external/QueueTorch``). We expose a wrapper here so that all CS2
learners (PPO, REINFORCE, pathwise) are discoverable side-by-side under
:mod:`or_benchmark.cs2`.

Pathwise gradient is **stationary-only** — the differentiable simulator
QueueTorch ships does not support the surge / time-inhomogeneous regimes
exercised by PPO and REINFORCE. Calling this with a non-stationary
scenario will raise inside QueueTorch.

Implementation note: QueueTorch's ``train/train_policy.py`` is a top-level
argparse script (not an importable function), and it reads configs from
``./configs/`` and writes ``./loss/`` relative to its own working directory.
This wrapper therefore subprocesses into the script with cwd set to
``external/QueueTorch/`` and forwards CLI args verbatim.

Example
-------
::

   python -m or_benchmark.cs2.experiment_pathwise -e ENV.yaml -m MODEL.yaml

Where ``ENV.yaml`` and ``MODEL.yaml`` are resolved against
``external/QueueTorch/configs/env/`` and ``external/QueueTorch/configs/model/``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


# external/QueueTorch lives at <repo-root>/external/QueueTorch.
# This file lives at <repo-root>/src/or_benchmark/cs2/training_pathwise.py.
# parents[0]=cs2, [1]=or_benchmark, [2]=src, [3]=<repo-root>.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_QTORCH_DIR = _REPO_ROOT / "external" / "QueueTorch"
_TRAIN_SCRIPT = _QTORCH_DIR / "train" / "train_policy.py"


def main(argv: list[str] | None = None) -> int:
    """Forward to QueueTorch's train_policy.py with cwd=external/QueueTorch/."""
    if not _TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"QueueTorch trainer not found at {_TRAIN_SCRIPT}. The vendored "
            "copy is missing; see external/README.md."
        )

    if argv is None:
        argv = sys.argv[1:]

    return subprocess.run(
        [sys.executable, str(_TRAIN_SCRIPT), *argv],
        cwd=_QTORCH_DIR,
    ).returncode


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
