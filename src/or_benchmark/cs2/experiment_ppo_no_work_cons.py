#!/usr/bin/env python3
"""CS2 PPO experiment entry point , no-mask + no-work-conservation variant.

This file is a thin CLI shim that dispatches into the shared
:mod:`or_benchmark.cs2.training_ppo` module with ``work_conservation=False``.

What changes from the default trainer:

- The action-feasibility mask is dropped when sampling actions; the policy
  is free to "serve" an empty class.
- If the policy picks an empty class, the env idles server 2 instead of
  silently routing to the non-empty class. The policy bears the cost of bad
  action choices directly (idle server time -> higher holding cost), giving
  PPO an honest training signal with no env-side override.

Everything else , env dynamics, training loop, baselines, plotting , is
identical to the work-conserving variant.

Usage
-----
::

    python -m or_benchmark.cs2.experiment_ppo_no_work_cons \\
        --env-cfg-yaml paper_experiments/configs/networks/cs2_stationary.yaml \\
        --label no_mask_no_workcons
"""

from .training_ppo import main as _main


def main() -> int | None:
    return _main(work_conservation=False)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
