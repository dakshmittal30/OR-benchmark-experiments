#!/usr/bin/env python3
"""REINFORCE experiment entry point , without any baseline (raw return).

Thin CLI shim that dispatches into
:mod:`or_benchmark.cs1.training_reinforce` with
``with_baseline=False``.

Per update, the trainer uses the raw reward-to-go directly as the
log-likelihood weight , textbook vanilla REINFORCE with only the unbiased
reward-to-go variance trick (no baseline subtraction, no normalisation).

Usage
-----
::

    python -m or_benchmark.cs1.experiment_reinforce_nobaseline \\
        --env-cfg-yaml paper_experiments/configs/networks/cs1_slowdown_symmetric.yaml \\
        --label nobaseline_main
"""

from .training_reinforce import main as _main


def main() -> int | None:
    return _main(with_baseline=False)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
