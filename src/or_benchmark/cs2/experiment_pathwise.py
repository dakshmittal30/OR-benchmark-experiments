#!/usr/bin/env python3
"""CS2 pathwise-gradient experiment entry point.

Thin CLI shim that dispatches into
:mod:`or_benchmark.cs2.training_pathwise`, which itself forwards to the
vendored QueueTorch trainer (``external/QueueTorch``).

Pathwise gradient is **stationary-only**; the differentiable simulator
QueueTorch ships does not support the surge / time-inhomogeneous regimes
exercised by PPO and REINFORCE.

Prerequisites
-------------
::

   cd external/QueueTorch && pip install -e .

Usage
-----
::

    python -m or_benchmark.cs2.experiment_pathwise [QueueTorch CLI flags]
"""

from .training_pathwise import main as _main


def main() -> int | None:
    return _main()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
