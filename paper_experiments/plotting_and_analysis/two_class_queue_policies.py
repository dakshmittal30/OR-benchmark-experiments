"""Regenerate the CS1 learned-policy heatmaps shown on the website.

Website figures
---------------
- ``cs1_no_slow_policy.png``        — classical regime
- ``cs1_k8_k25_policy.png``         — asymmetric slowdown
- ``cs1_k10_k10_policy.png``        — symmetric tight slowdown

Each is a 2-D probability heatmap ``P(serve queue 1)`` over the (q_1, q_2)
state space, computed from the trained PPO checkpoint for that instance.

The original implementation lived in ``paper_plots/make_plots.py``; we re-use
the helpers in :mod:`paper_experiments.plotting_and_analysis._plot_lib.plot_utils` and
:mod:`paper_experiments.plotting_and_analysis._plot_lib.runs` so behaviour is identical.

Usage
-----
::

   # All three regimes
   python -m paper_experiments.plotting_and_analysis.two_class_queue_policies

   # Just one
   python -m paper_experiments.plotting_and_analysis.two_class_queue_policies --instance symmetric
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# These imports require the analysis package to be installed (pip install -e .)
# and the artifacts to be present under paper_experiments/artifacts/.
from . import paper_style  # noqa: F401  (side-effect: applies paper-style rc)
from .common import FIGS_DIR
from ._plot_lib.plot_utils import (
    compute_policy_grid,
    load_actor_critic,
    plot_policy_probability,
    save_fig,
    set_paper_style,
)
from ._plot_lib.runs import CASE_STUDY_1


# Mapping: instance flag -> CS1Scenario key.
INSTANCE_KEYS = {
    "classical":  "cs1_no_slow",
    "asymmetric": "cs1_k8_k25",
    "symmetric":  "cs1_k10_k10",
}


def _load_run_cfg(scenario):
    """Read ppo_config block from results.json for this scenario's run."""
    run_dir = Path(scenario.sweep_dir) / scenario.config
    return json.loads((run_dir / "results.json").read_text())["ppo_config"], run_dir


def render_one(key: str, out_root: Path) -> Path:
    """Render the policy heatmap for the ``CS1Scenario`` whose ``key`` matches.

    Writes a single ``<key>_policy.{png,pdf}`` directly under ``out_root``.
    The filename matches the asset name on the companion website 1:1.
    """
    scenario = next(s for s in CASE_STUDY_1 if s.key == key)
    out_root.mkdir(parents=True, exist_ok=True)

    ppo_cfg, run_dir = _load_run_cfg(scenario)
    ckpt = "model_best.pt" if scenario.policy_checkpoint == "best" else "model_final.pt"

    actor_critic = load_actor_critic(
        model_path=str(run_dir / ckpt),
        obs_dim=2,                     # CS1 obs: [q1, q2]
        act_dim=3,                     # serve q1 / serve q2 / idle
        hidden=int(ppo_cfg.get("hidden", 20)),
        activation=str(ppo_cfg.get("activation", "tanh")),
    )
    grid = compute_policy_grid(
        actor_critic,
        q_max=scenario.q_max_plot,
        obs_scale=float(ppo_cfg.get("obs_scale", 1.0)),
        act_dim=3,
    )

    fig, _ = plot_policy_probability(grid, title="", k1=scenario.k1, k2=scenario.k2)
    save_fig(fig, out_root, f"{key}_policy")
    return out_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance",
        choices=list(INSTANCE_KEYS),
        default=None,
        help="Render only the named instance (default: all three).",
    )
    args = parser.parse_args(argv)

    set_paper_style()
    keys = [INSTANCE_KEYS[args.instance]] if args.instance else list(INSTANCE_KEYS.values())
    for key in keys:
        out_root = render_one(key, FIGS_DIR)
        print(f"wrote {out_root}/{key}_policy.{{png,pdf}}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
