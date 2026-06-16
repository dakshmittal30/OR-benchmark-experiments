#!/usr/bin/env python3
"""PPO experiment entry point for CS2 , work-conserving variant (default).

This file is a thin CLI shim that dispatches into the shared
:mod:`or_benchmark.cs2.training_ppo` module with ``work_conservation=True``.

Every piece of training logic , environment, policy network, baselines,
schedules, evaluation, plotting, and the PPO loop itself , lives in sibling
modules. See :mod:`or_benchmark.cs2` for the architecture map.

Usage
-----
::

    python -m or_benchmark.cs2.experiment_ppo_work_cons \\
        --env-cfg-yaml paper_experiments/configs/networks/cs2_stationary.yaml \\
        --label baseline \\
        --lr-policy 5e-4 --clip-ratio 0.20
"""

from .training_ppo import main as _main


def main() -> int | None:
    return _main(work_conservation=True)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
