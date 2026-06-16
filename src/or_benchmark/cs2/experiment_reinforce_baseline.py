#!/usr/bin/env python3
"""CS2 REINFORCE experiment entry point , with a batch-mean baseline.

Thin CLI shim that dispatches into
:mod:`or_benchmark.cs2.training_reinforce` with ``with_baseline=True``.

Per update, the trainer subtracts the batch mean of episode returns from
the per-step return-to-go before computing the policy gradient. Standard
variance-reduction trick.

Usage
-----
::

    python -m or_benchmark.cs2.experiment_reinforce_baseline \\
        --env-cfg-yaml paper_experiments/configs/networks/cs2_stationary.yaml \\
        --label baseline_main
"""

from .training_reinforce import main as _main


def main() -> int | None:
    return _main(with_baseline=True)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
