#!/usr/bin/env python3
"""REINFORCE experiment entry point , with a batch-mean baseline.

Thin CLI shim that dispatches into
:mod:`or_benchmark.cs1.training_reinforce` with
``with_baseline=True``.

Per update, the trainer subtracts the batch mean from the per-step
reward-to-go and normalises by the batch std before applying the
log-likelihood weight , the standard variance-reduction trick.

Usage
-----
::

    python -m or_benchmark.cs1.experiment_reinforce_baseline \\
        --env-cfg-yaml paper_experiments/configs/networks/cs1_slowdown_symmetric.yaml \\
        --label baseline_main
"""

from .training_reinforce import main as _main


def main() -> int | None:
    return _main(with_baseline=True)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
