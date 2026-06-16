#!/usr/bin/env python3
"""CS2 REINFORCE experiment entry point , without any baseline.

Thin CLI shim that dispatches into
:mod:`or_benchmark.cs2.training_reinforce` with ``with_baseline=False``.

Per update, the trainer uses the raw return-to-go directly as the policy-
gradient weight , no baseline subtraction, no normalisation.

Usage
-----
::

    python -m or_benchmark.cs2.experiment_reinforce_nobaseline \\
        --env-cfg-yaml paper_experiments/configs/networks/cs2_stationary.yaml \\
        --label nobaseline_main
"""

from .training_reinforce import main as _main


def main() -> int | None:
    return _main(with_baseline=False)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
