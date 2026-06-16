#!/usr/bin/env python3
"""CS1 PPO experiment entry point , no-mask + no-work-conservation variant.

This file is a thin CLI shim that dispatches into the shared
:mod:`or_benchmark.cs1.training_ppo` module with ``work_conservation=False``.

What changes from the default trainer:

- The action-feasibility mask is ignored when sampling actions; queue actions
  are always available, even when that queue is empty.
- If the policy picks an infeasible action, the env treats it as IDLE rather
  than substituting a valid action.

Together these implement the "lift work-conservation" experiment described in
the *Restricting the policy class* section of the paper. Everything else ,
env dynamics, training loop, baselines, plotting , is identical to the
masked trainer.

Usage
-----
::

    python -m or_benchmark.cs1.experiment_ppo_no_work_cons \\
        --env-cfg-yaml paper_experiments/configs/networks/cs1_slowdown_symmetric.yaml \\
        --label no_mask_no_workcons
"""

from .training_ppo import main as _main


def main() -> int | None:
    return _main(work_conservation=False)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main() or 0)
