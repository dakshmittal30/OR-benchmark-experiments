"""CS2 - standalone policy-map panels (website-focused).

Three figures, each emitted directly under ``paper_experiments/figures/`` with
the website's asset name:

  1. ``cs2_normal_dp.{png,pdf}``    - DP optimal policy on stationary system, P(serve Q1).
  2. ``cs2_normal_ppo.{png,pdf}``   - PPO policy on stationary system (setA_conservative, T=5000 final).
  3. ``cs2_surge_ppo.{png,pdf}``    - PPO policy through the service-rate surge
                                      (setA_conservative, T=1500 final), three t/T slices in a row.

Style: paper_style + ACTION_COLORS + diverging_prob_cmap(). The only annotation
on the surge panel is the time slice :math:`t/T = \\cdot`.

Action semantics:  serve Q1 on S2 (= PPO action 0)  /  serve Q2 on S2 (= PPO action 1).
State (q1, q2); holding cost 10*q1 + q2.

The upstream pipeline also produced 'hard' (argmax) variants of each panel;
those are intentionally omitted here because the website uses only the soft
(probability-heatmap) variants.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Data location (artifacts/ in-repo, or OR_BENCH_DATA_ROOT, or ./runs/).
from ._data_root import cs1_root as _cs1_root_fn, cs2_root as _cs2_root_fn  # noqa: E402
_CS1_ROOT = _cs1_root_fn()  # noqa: E402
_CS2_ROOT = _cs2_root_fn()  # noqa: E402



from ._plot_lib.plot_utils import (                                            # noqa: E402
    ACTION_COLORS, PolicyGrid, compute_policy_grid, diverging_prob_cmap,
    plot_policy_argmax, plot_policy_probability, save_fig, set_paper_style,
)
from matplotlib.colors import ListedColormap  # noqa: E402
from ._plot_lib.plot_utils import ActorCritic                                   # noqa: E402

set_paper_style()

from .common import FIGS_DIR as _FIGS_ROOT  # noqa: E402

# Flat output: figures land directly under paper_experiments/figures/.
OUT_DIR = _FIGS_ROOT
OUT_DIR.mkdir(parents=True, exist_ok=True)

CS2 = _CS2_ROOT
# The DP .npz lives under cs2/dp_policies/ (separate tier from cs2/results/).
DP_NPZ = CS2.parent / "dp_policies" / "n_model_dp_l1_0.9_l2_0.8_mu1_1.0_mu2_1.0_mu3_1.0_h1_10.0_h2_1.0_results.npz"

NORMAL_PPO = (CS2 / "results_cs2_setting2_normal_lam0.90-0.80_mu1-1-1_T5000"
              / "ppo" / "setA_conservative" / "model_final.pt")      # T=5000
SLOWDOWN_PPO = (CS2 / "results_cs2_setting2_slowdown_lam0.90-0.80_mu21_to0.4_in0.35-0.70_T1500"
                / "ppo" / "setA_conservative" / "model_final.pt")    # T=1500
OBS_SCALE = 20.0
HIDDEN = 64
ACTIVATION = "relu"
Q_MAX = 40
TAU_SLICES = [0.20, 0.50, 0.85]

# Succinct legend labels (server 2 always picks which queue to serve).
ACT_LABELS = (r"Serve $Q_1$", r"Serve $Q_2$")


def _load(model_path, obs_dim):
    m = ActorCritic(obs_dim=obs_dim, act_dim=2, hidden=HIDDEN, activation=ACTIVATION, v_hidden3=10)
    m.load_state_dict(torch.load(model_path, map_location="cpu"))
    m.eval()
    return m


def _ppo_grid(model, obs_dim, t_frac=None):
    g = compute_policy_grid(model, q_max=Q_MAX, obs_scale=OBS_SCALE, act_dim=2, t_frac=t_frac)
    # use the paper "on S2" action labels
    g.labels = list(ACT_LABELS)
    g.colors = [ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"]]
    return g


def _dp_grid(policy_opt):
    """Build a PolicyGrid from the deterministic DP policy {1,2}: argmax = {0,1},
    p_serve_q1 = 0/1 indicator on the interior (NaN where nothing to serve)."""
    P = policy_opt[:Q_MAX + 1, :Q_MAX + 1].astype(int)        # values {1,2}
    argmax = (P - 1)                                           # {0,1}
    prob = np.full_like(P, np.nan, dtype=float)
    for q1 in range(Q_MAX + 1):
        for q2 in range(Q_MAX + 1):
            if q1 == 0 and q2 == 0:
                argmax[q1, q2] = -1
                continue
            if q1 == 0:
                argmax[q1, q2] = 1
            elif q2 == 0:
                argmax[q1, q2] = 0
            if q1 > 0 and q2 > 0:
                prob[q1, q2] = 1.0 if argmax[q1, q2] == 0 else 0.0
    return PolicyGrid(argmax=argmax, p_serve_q1=prob,
                      labels=list(ACT_LABELS),
                      colors=[ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"]])


def _annotate_tau(ax, t):
    """Small in-axes label for the time slice (no titles anywhere)."""
    ax.text(0.04, 0.96, rf"$t/T = {t:.2f}$", transform=ax.transAxes,
            ha="left", va="top", fontsize=13,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.92))


def _caption_below(ax, text):
    """Large caption centred below each panel (used for t/T slices / no-surge)."""
    ax.text(0.5, -0.28, text, transform=ax.transAxes,
            ha="center", va="top", fontsize=22)


def _single_argmax(grid, name):
    fig, _ = plot_policy_argmax(grid, title="")
    save_fig(fig, str(OUT_DIR), name)
    plt.close(fig)


def _single_prob(grid, name):
    fig, ax = plot_policy_probability(grid, title="", show_cbar=True)
    ax.set_title("")                                           # strip the P(serve Q1) header
    save_fig(fig, str(OUT_DIR), name)
    plt.close(fig)


def _row(grids, kind, name):
    """3 (q1, q2) panels side by side; the only annotation is t/T (no titles)."""
    n = len(grids)
    if kind == "argmax":
        fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4))
        for i, (ax, (g, t)) in enumerate(zip(axes, grids)):
            plot_policy_argmax(g, title="", ax=ax)
            _annotate_tau(ax, t)
            if i > 0:                                          # one legend / y-label for the row
                ax.set_ylabel("")
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()
    else:
        fig, axes = plt.subplots(1, n, figsize=(4.6 * n + 0.8, 4.4),
                                 constrained_layout=True)
        im = None
        for i, (ax, (g, t)) in enumerate(zip(axes, grids)):
            _, ax = plot_policy_probability(g, title="", ax=ax, show_cbar=False)
            ax.set_title("")
            _annotate_tau(ax, t)
            if i > 0:
                ax.set_ylabel("")
            im = ax.images[0]
        cbar = fig.colorbar(im, ax=list(axes), shrink=0.82, pad=0.02)
        cbar.ax.tick_params(labelsize=10)
        cbar.outline.set_linewidth(0.6)
    if kind == "argmax":
        fig.tight_layout()
    save_fig(fig, str(OUT_DIR), name)
    plt.close(fig)


def _soft_row(items, name):
    """Soft P(serve Q1) panels in a row; large caption below each panel.

    ``items`` is a list of (PolicyGrid, caption) — the caption is the no-surge
    label for the first panel and the t/T slice for the rest.  No in-axes box.
    """
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n + 0.8, 4.8),
                             constrained_layout=True)
    im = None
    for i, (ax, (g, caption)) in enumerate(zip(axes, items)):
        _, ax = plot_policy_probability(g, title="", ax=ax, show_cbar=False)
        ax.set_title("")
        ax.set_xlabel(r"$q_1$", fontsize=22)
        ax.tick_params(axis="both", labelsize=16)
        if i == 0:
            ax.set_ylabel(r"$q_2$", fontsize=22)
        else:
            ax.set_ylabel("")
        _caption_below(ax, caption)
        im = ax.images[0]
    cbar = fig.colorbar(im, ax=list(axes), shrink=0.82, pad=0.02)
    cbar.ax.tick_params(labelsize=14)
    cbar.outline.set_linewidth(0.6)
    save_fig(fig, str(OUT_DIR), name)
    plt.close(fig)


def main():
    """Produces the 3 CS2 policy heatmaps used on the website:

    * ``cs2_normal_dp.{png,pdf}``    - DP optimal policy on stationary system.
    * ``cs2_normal_ppo.{png,pdf}``   - PPO policy on stationary system.
    * ``cs2_surge_ppo.{png,pdf}``    - PPO policy through the service-rate surge.

    These are the soft (probability) variants; the argmax/hard variants from
    the upstream pipeline are intentionally omitted.
    """
    z = np.load(DP_NPZ)
    policy_opt = z["policy_opt"]

    # CS2 normal: PPO + DP
    nppo = _load(NORMAL_PPO, obs_dim=2)
    n_grid = _ppo_grid(nppo, obs_dim=2)
    _single_prob(n_grid, "cs2_normal_ppo")

    dp_grid = _dp_grid(policy_opt)
    _single_prob(dp_grid, "cs2_normal_dp")

    # CS2 surge: PPO through 3 t/T slices (preceded by a no-surge reference)
    sppo = _load(SLOWDOWN_PPO, obs_dim=3)
    s_grids = [(_ppo_grid(sppo, obs_dim=3, t_frac=t), t) for t in TAU_SLICES]
    soft_items = [(n_grid, "No surge")] + [
        (g, rf"$t/T = {t:.2f}$") for (g, t) in s_grids
    ]
    _soft_row(soft_items, "cs2_surge_ppo")

    print("=== CS2 policy panels (website) ===")
    print(f"  normal PPO  : {NORMAL_PPO}")
    print(f"  slowdown PPO: {SLOWDOWN_PPO}")
    print(f"  DP npz      : {DP_NPZ.name}")
    print(f"  -> {OUT_DIR}/  (3 figures: cs2_normal_dp, cs2_normal_ppo, cs2_surge_ppo)")


if __name__ == "__main__":
    main()
