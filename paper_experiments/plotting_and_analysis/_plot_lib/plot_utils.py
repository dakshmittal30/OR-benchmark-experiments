"""Utilities for generating publication-quality plots for the OR benchmark paper.

Provides:
    - Shared matplotlib styling (paper theme).
    - ActorCritic loader compatible with the PPO runs in both case studies.
    - Policy-map computation on a (q1, q2) grid (optionally conditioned on t/T).
    - Individual plotting primitives: argmax map, probability heatmap,
      training/eval learning curve, DP policy map.

Each plot is rendered to its own figure so downstream LaTeX can arrange
panels side-by-side via subfigures.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

PAPER_RC = {
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "0.85",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "image.cmap": "viridis",
    "mathtext.fontset": "cm",
}


# Action colors — colorblind-friendly, high contrast
ACTION_COLORS = {
    "serve_q1": "#2E86AB",   # deep blue
    "serve_q2": "#E8871E",   # warm amber
    "idle":     "#BDBDBD",   # neutral grey
}


def set_paper_style() -> None:
    """Apply the paper-wide matplotlib rcParams."""
    mpl.rcParams.update(PAPER_RC)


def diverging_prob_cmap() -> LinearSegmentedColormap:
    """Diverging colormap for P(serve Q1): blue → white → red."""
    return LinearSegmentedColormap.from_list(
        "prob_q1",
        ["#1F4E79", "#6FA8DC", "#F4F4F4", "#F6B26B", "#B02D2D"],
        N=256,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    """Mirrors the ActorCritic used in Case-study 1 & 2 PPO scripts."""

    def __init__(
        self,
        obs_dim: int = 2,
        act_dim: int = 3,
        hidden: int = 64,
        activation: str = "relu",
        v_hidden3: int | None = None,
    ):
        super().__init__()
        act_fn = nn.ReLU if activation == "relu" else nn.Tanh
        if v_hidden3 is None:
            v_hidden3 = max(hidden // 2, 10)
        self.pi_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
        )
        self.pi = nn.Linear(hidden, act_dim)
        self.v_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
            nn.Linear(hidden, v_hidden3), act_fn(),
        )
        self.v = nn.Linear(v_hidden3, 1)

    def forward(self, obs):
        return self.pi(self.pi_trunk(obs)), self.v(self.v_trunk(obs)).squeeze(-1)


def load_actor_critic(
    model_path: str,
    obs_dim: int,
    act_dim: int,
    hidden: int,
    activation: str,
    v_hidden3: int = 10,
) -> ActorCritic:
    model = ActorCritic(
        obs_dim=obs_dim, act_dim=act_dim, hidden=hidden,
        activation=activation, v_hidden3=v_hidden3,
    )
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Policy-map computation
# ---------------------------------------------------------------------------


@dataclass
class PolicyGrid:
    argmax: np.ndarray         # (q_max+1, q_max+1) int, -1 where undefined
    p_serve_q1: np.ndarray     # (q_max+1, q_max+1) float in [0,1], nan undefined
    labels: list[str]
    colors: list[str]

    @property
    def q_max(self) -> int:
        return self.argmax.shape[0] - 1


def compute_policy_grid(
    model: ActorCritic,
    q_max: int = 50,
    obs_scale: float = 1.0,
    act_dim: int = 3,
    t_frac: float | None = None,
    mask_empty_queues: bool = True,
    suppress_idle: bool = True,
) -> PolicyGrid:
    """Run the learned policy on a (q1, q2) grid and return argmax + P(serve Q1).

    Args:
        model: Trained ActorCritic.
        q_max: Maximum queue length displayed on each axis.
        obs_scale: Scaling divisor applied to the raw observations during training.
        act_dim: 3 for the single-server case (q1 / q2 / idle); 2 for the N-model.
        t_frac: Optional normalized time (t/T in [0,1]) appended as 3rd obs dim.
        mask_empty_queues: If True, disables infeasible actions (e.g. serve Q1 when q1=0).
        suppress_idle: If True and act_dim == 3, also masks the Idle logit so
            the argmax reduces to {Serve Q_1, Serve Q_2}. The P(serve Q_1)
            heatmap is then computed relative to the two serving actions only
            (idle probability is excluded). The (0, 0) corner keeps an empty
            entry since there is literally nothing to serve.
    """
    has_time = t_frac is not None
    argmax = np.full((q_max + 1, q_max + 1), -1, dtype=int)
    prob = np.full((q_max + 1, q_max + 1), np.nan, dtype=float)

    # Labels / colors — suppress the "Idle" entry from the legend once the
    # Idle action itself is masked out.
    if act_dim == 3 and not suppress_idle:
        labels = [r"Serve $Q_1$", r"Serve $Q_2$", "Idle"]
        colors = [ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"], ACTION_COLORS["idle"]]
    elif act_dim == 3 and suppress_idle:
        labels = [r"Serve $Q_1$", r"Serve $Q_2$"]
        colors = [ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"]]
    else:
        labels = [r"Serve $Q_1$ on $S_2$", r"Serve $Q_2$ on $S_2$"]
        colors = [ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"]]

    for q1 in range(q_max + 1):
        for q2 in range(q_max + 1):
            obs_list = [q1 / obs_scale, q2 / obs_scale]
            if has_time:
                obs_list.append(float(t_frac))
            obs = torch.tensor(obs_list, dtype=torch.float32).unsqueeze(0)

            if mask_empty_queues and q1 == 0 and q2 == 0:
                # Nothing to serve; leave this cell unlabeled.
                continue

            with torch.no_grad():
                logits, _ = model(obs)
                logits = logits.clone().squeeze(0).numpy()

            if mask_empty_queues:
                if q1 == 0:
                    logits[0] = -1e9
                if q2 == 0 and len(logits) >= 2:
                    logits[1] = -1e9
            if act_dim == 3 and suppress_idle:
                logits[2] = -1e9

            exp = np.exp(logits - logits.max())
            probs = exp / exp.sum()

            # When suppressing Idle, renormalise onto {Serve Q_1, Serve Q_2}
            # so P(serve Q_1) is a conditional-on-serving probability.
            if act_dim == 3 and suppress_idle:
                s = probs[0] + probs[1]
                if s > 0:
                    p_q1 = probs[0] / s
                else:
                    p_q1 = np.nan
            else:
                p_q1 = float(probs[0])

            argmax[q1, q2] = int(np.argmax(probs))
            if (not mask_empty_queues) or (q1 > 0 and q2 > 0):
                prob[q1, q2] = p_q1

    return PolicyGrid(argmax=argmax, p_serve_q1=prob, labels=labels, colors=colors)


# ---------------------------------------------------------------------------
# Plot primitives
# ---------------------------------------------------------------------------


def _threshold_lines(ax, k1: int | None, k2: int | None, q_max: int):
    """Overlay dashed slowdown-threshold markers if inside the plotted region."""
    line_kw = dict(color="#333333", linestyle=":", linewidth=1.2, alpha=0.85, zorder=3)
    if k1 is not None and 0 < k1 < q_max:
        ax.axvline(x=k1 - 0.5, **line_kw)
    if k2 is not None and 0 < k2 < q_max:
        ax.axhline(y=k2 - 0.5, **line_kw)


def plot_policy_argmax(
    grid: PolicyGrid,
    *,
    title: str = "",
    k1: int | None = None,
    k2: int | None = None,
    figsize: tuple[float, float] = (4.6, 4.4),
    ax=None,
):
    """Categorical argmax-policy heatmap."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    n_actions = len(grid.labels)
    cmap = ListedColormap(grid.colors)
    im = ax.imshow(
        grid.argmax.T, origin="lower", cmap=cmap,
        vmin=-0.5, vmax=n_actions - 0.5, aspect="equal",
        interpolation="nearest",
    )
    ax.set_xlabel(r"$q_1$", fontsize=17)
    ax.set_ylabel(r"$q_2$", fontsize=17)
    if title:
        ax.set_title(title, fontsize=15, pad=6)

    _threshold_lines(ax, k1, k2, grid.q_max)

    handles = [Patch(facecolor=c, edgecolor="white", linewidth=0.5, label=l)
               for c, l in zip(grid.colors, grid.labels)]
    ax.legend(
        handles=handles, loc="upper right", fontsize=11,
        framealpha=0.9, borderpad=0.5, handlelength=1.2, handleheight=1.0,
    )
    ax.grid(False)
    return fig, ax


def plot_policy_probability(
    grid: PolicyGrid,
    *,
    title: str = "",
    k1: int | None = None,
    k2: int | None = None,
    figsize: tuple[float, float] = (4.9, 4.6),
    ax=None,
    show_cbar: bool = True,
):
    """Continuous P(serve Q1) heatmap.

    The quantity displayed — :math:`P(\\mathrm{serve}\\ Q_1)` — is placed at the
    top of the axes (via a suptitle-style header) so the colorbar can stay
    unlabeled, which reads much cleaner than a rotated sidebar label.
    `title` is used as an optional sub-header for the configuration (e.g.
    "k_1 = 8, k_2 = 25").
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    cmap = diverging_prob_cmap()
    im = ax.imshow(
        grid.p_serve_q1.T, origin="lower", cmap=cmap,
        vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest",
    )
    ax.set_xlabel(r"$q_1$", fontsize=17)
    ax.set_ylabel(r"$q_2$", fontsize=17)

    # Header: "P(serve Q_1)" plus, if the caller provided one, a small
    # parenthesised annotation (e.g. "(k_1 = 8, k_2 = 25)" for CS-1 or
    # "(t/T = 0.20)" for the time-varying CS-2 scenarios).  The parens are
    # rendered in math mode so the weight matches P(serve Q_1).
    header = r"$P(\mathrm{serve}\ Q_1)$"
    if title:
        expr = title.strip()
        if expr.startswith("$") and expr.endswith("$"):
            expr = expr[1:-1]
        header = header + r"$\ \ (" + expr + r")$"
    ax.set_title(header, fontsize=15, pad=8)

    _threshold_lines(ax, k1, k2, grid.q_max)

    if show_cbar:
        cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
        cbar.ax.tick_params(labelsize=10)
        cbar.outline.set_linewidth(0.6)
    ax.grid(False)
    return fig, ax


#: Baselines that should never appear on a training curve (too distracting /
#: essentially redundant with another baseline). Matched against the pretty
#: label assembled in `make_plots._baselines_from_results`.
_BASELINE_LABEL_BLOCKLIST = {
    r"Reverse $c\mu$",
    r"Normalized threshold",
    r"$Q_1$ priority",
    r"$Q_2$ priority",
    r"Affine threshold",
}

#: Baselines that must always appear on the training curve, regardless of the
#: ``baseline_clip`` filter. The OR literature anchors results to these, so the
#: plot should show them even when they happen to be far worse than PPO.
_BASELINE_LABEL_ALWAYS_SHOW = {
    r"Random",
    r"$c\mu$-rule",
}


def plot_training_curve(
    hist: dict,
    *,
    title: str = "",
    figsize: tuple[float, float] = (7.0, 3.8),
    baselines: dict[str, float] | None = None,
    y_log: bool = False,
    x_key: str = "update_idx",
    train_key: str = "train_batch_cost_rate",
    eval_key: str = "eval_cost_rate",
    ylabel: str = "Cost rate",
    smooth_window: int | None = None,
    baseline_clip: float | None = 3.0,
    ymax_padding: float = 1.15,
    baseline_blocklist: set[str] | None = None,
):
    """Training batch mean + eval curve with baseline hlines.

    Args:
        baseline_clip: Drop baselines whose value exceeds this multiple of the best
            eval cost rate, to prevent a single blown-up baseline (e.g.
            ``Q1-priority`` in the N-model) from squashing the informative
            portion of the curve. Set to ``None`` to disable.
        ymax_padding: Upper y-limit = max(curve values, kept baselines) * this.
        baseline_blocklist: Drop baselines whose (pretty) label is in this set.
            Defaults to :data:`_BASELINE_LABEL_BLOCKLIST`.
    """
    if baseline_blocklist is None:
        baseline_blocklist = _BASELINE_LABEL_BLOCKLIST

    fig, ax = plt.subplots(figsize=figsize)

    train_x = np.asarray(hist[x_key])
    train_y = np.asarray(hist[train_key])

    train_color = "#4C78A8"
    train_smooth_color = "#30436A"
    eval_color = "#C94A4A"

    ax.plot(
        train_x, train_y,
        color=train_color, alpha=0.30, linewidth=0.8, zorder=2,
        label="Train (batch)",
    )
    if smooth_window and smooth_window > 1:
        w = min(smooth_window, len(train_y))
        kern = np.ones(w) / w
        smoothed = np.convolve(train_y, kern, mode="valid")
        ax.plot(train_x[w - 1:], smoothed,
                color=train_smooth_color, linewidth=1.6, zorder=3,
                label="Train (smoothed)")

    eval_x_key = "eval_" + x_key if "eval_" + x_key in hist else x_key
    eval_y_arr = None
    if eval_x_key in hist and eval_key in hist:
        eval_x = np.asarray(hist[eval_x_key])
        eval_y_arr = np.asarray(hist[eval_key])
        ax.plot(
            eval_x, eval_y_arr,
            color=eval_color, marker="o", markersize=3.8,
            linewidth=1.8, zorder=5,
            markeredgecolor="white", markeredgewidth=0.6,
            label="Eval",
        )

    best_eval = np.nanmin(eval_y_arr) if eval_y_arr is not None and len(eval_y_arr) else None

    kept_baselines = []
    if baselines:
        palette = ["#5A9E6F", "#B07AA1", "#B58900", "#59A14F", "#76B7B2", "#9467BD"]
        clip_thresh = None
        if best_eval is not None and baseline_clip is not None:
            clip_thresh = baseline_clip * best_eval
        idx = 0
        for name, val in baselines.items():
            if val is None or not np.isfinite(val):
                continue
            if name in baseline_blocklist:
                continue
            # Always-show baselines bypass the clip filter; everything else
            # may still be dropped if it dwarfs the PPO curve.
            if name not in _BASELINE_LABEL_ALWAYS_SHOW:
                if clip_thresh is not None and val > clip_thresh:
                    continue
            color = palette[idx % len(palette)]
            idx += 1
            ax.axhline(
                val, linestyle="--", linewidth=1.1,
                color=color, alpha=0.85, zorder=4,
                label=f"{name} = {val:.2f}",
            )
            kept_baselines.append(val)

    if y_log:
        ax.set_yscale("log")
    else:
        # Tight upper bound so the plot isn't dominated by absurd baselines
        candidates = []
        if eval_y_arr is not None:
            candidates.append(float(np.nanmax(eval_y_arr)))
        if len(train_y):
            q95 = float(np.nanpercentile(train_y, 95))
            candidates.append(q95)
        candidates.extend(kept_baselines)
        if candidates:
            ax.set_ylim(top=max(candidates) * ymax_padding)
        ax.set_ylim(bottom=0 if (ymax_padding and min(candidates) > 0) else None)

    ax.set_xlabel("Step", fontsize=15)
    ax.set_ylabel(ylabel, fontsize=14)
    if title:
        ax.set_title(title, fontsize=15, pad=6)
    ax.legend(loc="best", fontsize=11, ncol=2, columnspacing=1.0, handlelength=2.2,
              framealpha=0.9)
    return fig, ax


def plot_dp_policy(
    policy: np.ndarray,
    *,
    plot_max: int = 100,
    threshold: int | None = None,
    title: str = "",
    figsize: tuple[float, float] = (4.8, 4.6),
    action_labels: tuple[str, str] = (r"Serve $Q_1$ on $S_2$", r"Serve $Q_2$ on $S_2$"),
    ax=None,
):
    """Plot an N-model DP policy (values 1 or 2).

    If ``threshold`` is given, a white dashed vertical line is drawn at
    ``q_1 = threshold + 1`` and included in the legend as
    "Asymptotic threshold ($q_1 > T$)".
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    M = plot_max
    policy_sub = policy[:M + 1, :M + 1]
    # Map {1,2} → {0,1} so ListedColormap works cleanly
    disp = (policy_sub - 1).astype(int)
    cmap = ListedColormap([ACTION_COLORS["serve_q1"], ACTION_COLORS["serve_q2"]])
    ax.imshow(
        disp.T, origin="lower", cmap=cmap,
        vmin=-0.5, vmax=1.5, aspect="equal", interpolation="nearest",
    )
    ax.set_xlabel(r"$q_1$", fontsize=17)
    ax.set_ylabel(r"$q_2$", fontsize=17)
    if title:
        ax.set_title(title, fontsize=15, pad=6)

    handles = [
        Patch(facecolor=cmap.colors[0], edgecolor="white", linewidth=0.5,
              label=action_labels[0]),
        Patch(facecolor=cmap.colors[1], edgecolor="white", linewidth=0.5,
              label=action_labels[1]),
    ]
    if threshold is not None:
        # Dashed vertical line at the asymptotic threshold
        thr_line = ax.axvline(
            threshold + 0.5, color="#F4F4F4", linestyle="--", linewidth=1.6, zorder=5,
        )
        handles.append(Line2D(
            [0], [0], color="#8A8A8A", linestyle="--", linewidth=1.8,
            label=fr"Asymptotic threshold: $q_1 > {threshold}$",
        ))

    ax.legend(
        handles=handles, loc="upper right", fontsize=11,
        framealpha=0.92, borderpad=0.55, handlelength=1.6, handleheight=1.1,
    )
    ax.grid(False)
    return fig, ax


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def load_results(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "results.json")) as f:
        return json.load(f)


def save_fig(fig, out_dir: str, name: str, formats: Iterable[str] = ("pdf", "png")) -> list[str]:
    """Save figure to multiple formats; returns written paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in formats:
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p)
        paths.append(p)
    return paths
