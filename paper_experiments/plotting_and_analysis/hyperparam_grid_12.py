"""Experiment 1 — No Universal Winner (config × instance rank instability, CS1).

Claim: the top-ranked PPO config on one benchmark instance is not the top on
others. A benchmark *suite* is required to identify configs that are robust.

Metric: **final cost** (cost rate at the end of PPO training — `ppo_final`).

Output (website-focused):
  - ``figures/data/cs1_hp_grid_costs.csv``  - final-cost matrix (configs x
    instances) consumed by the companion website's interactive heatmap.
    The website renders the heatmap in JavaScript; no static PNG is emitted.

The upstream pipeline also produced rank + relative-cost heatmaps + a takeaway
markdown; the ``_write_takeaway`` and ``_plot_*_heatmap`` helpers in this file
are kept callable but no longer wired into ``main``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Data location (artifacts/ in-repo, or OR_BENCH_DATA_ROOT, or ./runs/).
from ._data_root import cs1_root as _cs1_root_fn, cs2_root as _cs2_root_fn  # noqa: E402
_CS1_ROOT = _cs1_root_fn()  # noqa: E402
_CS2_ROOT = _cs2_root_fn()  # noqa: E402



from . import paper_style  # noqa: E402
from .common import (  # noqa: E402
    ANALYSIS_DIR,
    FIGS_DIR as _FIGS_ROOT,
    common_configs,
    cost_matrix,
    load_case_study,
    rank_matrix,
)

paper_style.apply()

# Outputs go to figures/data/ (CSV consumed by the website's interactive
# heatmap). No PNG is shipped to the website for this experiment.
FIGS_DIR = _FIGS_ROOT / "data"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(exist_ok=True)

# Mathematical labels for the CS1 slowdown-threshold instances (paper-final).
INSTANCE_MATH_LABELS = {
    "k8_k25":  "$k_1=8$\n$k_2=25$",
    "k8_k200": "$k_1=8$\n$k_2=200$",
    "k10_k10": "$k_1=10$\n$k_2=10$",
    "k20_k20": "$k_1=20$\n$k_2=20$",
    "no_slow": "No\nslowdown",
}


# ── helpers ────────────────────────────────────────────────────────────────

def _relative_cost_matrix(cost_mat):
    """For each column, divide by the column's minimum to get relative cost."""
    data = np.array([[np.nan if v is None else v for v in row] for row in cost_mat],
                    dtype=float)
    ratios = np.full_like(data, np.nan)
    for j in range(data.shape[1]):
        col = data[:, j]
        m = np.nanmin(col) if np.any(~np.isnan(col)) else np.nan
        if np.isnan(m) or m <= 0:
            continue
        ratios[:, j] = col / m
    return ratios


def _subset_configs(configs, ranks, target_k: int = 10, k_per: int | None = None):
    """Union of the best `k_per` configs on each instance (column).

    If `k_per` is None it is derived from `target_k` (≈ target_k / n_instances);
    pass `k_per` explicitly to say e.g. "top 3 per instance" directly.
    """
    n_cols = len(ranks[0]) if ranks and ranks[0] is not None else 0
    if n_cols == 0:
        return configs[:(k_per or target_k)]
    if k_per is None:
        k_per = max(1, int(round(target_k / n_cols)))
    chosen = set()
    for j in range(n_cols):
        col = [(ranks[r][j], configs[r]) for r in range(len(configs))
               if ranks[r][j] is not None]
        col.sort()
        for _, name in col[:k_per]:
            chosen.add(name)
    mean_rank = {}
    for i, cfg in enumerate(configs):
        rs = [ranks[i][j] for j in range(n_cols) if ranks[i][j] is not None]
        mean_rank[cfg] = float(np.mean(rs)) if rs else float("inf")
    return sorted(chosen, key=lambda c: mean_rank[c])


# ── plots ──────────────────────────────────────────────────────────────────

def _plot_rank_heatmap(configs, instances, ranks, title, out_path):
    data = np.array([[np.nan if r is None else r for r in row] for row in ranks],
                    dtype=float)
    mean_r = np.nanmean(data, axis=1)
    order = np.argsort(np.where(np.isnan(mean_r), np.inf, mean_r))
    data = data[order]
    configs_sorted = [configs[i] for i in order]

    vmax = np.nanmax(data) if np.any(~np.isnan(data)) else len(configs_sorted)
    fig_h = max(3.0, 0.26 * len(configs_sorted) + 1.5)
    fig, ax = plt.subplots(figsize=(max(4, 1.15 * len(instances) + 4.0), fig_h))
    im = ax.imshow(data, aspect="auto", cmap="viridis_r",
                   interpolation="nearest", vmin=1, vmax=vmax)
    ax.set_xticks(range(len(instances)))
    ax.set_xticklabels(instances, rotation=30, ha="right")
    ax.set_yticks(range(len(configs_sorted)))
    ax.set_yticklabels(configs_sorted, fontsize=8)
    ax.set_title(title)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Rank (1 = best by final cost)")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, int(v), ha="center", va="center",
                        fontsize=7, color="white" if v > vmax / 2 else "black")
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_relcost_heatmap(configs, instances, cost_mat, title, out_path,
                          vmax_cap: float = 3.0, clean: bool = False):
    """Relative-cost heatmap.

    ``clean=True`` → paper-final styling: no title, rows renamed "Config N",
    instances shown with math labels, larger fonts, and a linear colorbar
    (evenly-spaced ticks) whose *colormap* is warped (gamma < 1) so the
    green→yellow→red transition happens fast over the low range — 1.1×
    already reads yellow — while ≥1.5× saturates at deep red. Cell-text
    color is chosen by background luminance so it stays readable.
    """
    ratios = _relative_cost_matrix(cost_mat)
    mean_r = np.nanmean(ratios, axis=1)
    order = np.argsort(np.where(np.isnan(mean_r), np.inf, mean_r))
    ratios = ratios[order]
    configs_sorted = [configs[i] for i in order]

    data_clip = np.clip(ratios, 1.0, vmax_cap)
    cmap = plt.get_cmap("RdYlGn_r")

    if clean:
        # Linear colorbar (evenly-spaced ticks); the *colormap* is warped
        # (gamma < 1) so the colors change fast over the low range — 1.1x
        # reads yellow. Values >= 1.5x saturate at deep red.
        CLEAN_VMAX = 1.5
        _warp = np.linspace(0.0, 1.0, 256) ** 0.45
        cmap = LinearSegmentedColormap.from_list(
            "RdYlGn_r_fast", plt.get_cmap("RdYlGn_r")(_warp))
        norm = Normalize(vmin=1.0, vmax=CLEAN_VMAX)
        fig_h = max(5.0, 0.46 * len(configs_sorted) + 2.0)
        fig_w = max(7.0, 1.55 * len(instances) + 3.5)
    else:
        norm = None
        fig_h = max(3.0, 0.26 * len(configs_sorted) + 1.5)
        fig_w = max(4, 1.15 * len(instances) + 4.0)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    if clean:
        im = ax.imshow(data_clip, aspect="auto", cmap=cmap, norm=norm,
                       interpolation="nearest")
    else:
        im = ax.imshow(data_clip, aspect="auto", cmap=cmap,
                       vmin=1.0, vmax=vmax_cap, interpolation="nearest")

    ax.set_xticks(range(len(instances)))
    ax.set_yticks(range(len(configs_sorted)))
    if clean:
        xlabels = [INSTANCE_MATH_LABELS.get(s, s) for s in instances]
        ax.set_xticklabels(xlabels, rotation=0, ha="center", fontsize=16)
        ax.set_yticklabels([f"Config {i + 1}" for i in range(len(configs_sorted))],
                           fontsize=16)
    else:
        ax.set_xticklabels(instances, rotation=30, ha="right")
        ax.set_yticklabels(configs_sorted, fontsize=8)
        ax.set_title(title)
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax)
    if clean:
        cbar.ax.tick_params(labelsize=14)
        cticks = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        cbar.set_ticks(cticks)
        cbar.set_ticklabels([f"{t:.1f}×" for t in cticks[:-1]]
                            + [r"$\geq 1.5\times$"])
    else:
        cbar.set_label(f"Final cost ÷ best on instance (clip {vmax_cap:.0f}×)")

    for i in range(ratios.shape[0]):
        for j in range(ratios.shape[1]):
            v = ratios[i, j]
            if np.isnan(v):
                continue
            label = f"{v:.2f}×" if v < 10 else f"{v:.1f}×"
            if clean:
                rgba = cmap(norm(data_clip[i, j]))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                color = "black" if lum > 0.6 else "white"
                fs = 14
            else:
                color = "white" if data_clip[i, j] > 2.0 else "black"
                fs = 7
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=fs, color=color)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_subset_bars(configs, instances, cost_mat, title, out_path):
    ratios = _relative_cost_matrix(cost_mat)
    mean_r = np.nanmean(ratios, axis=1)
    order = np.argsort(np.where(np.isnan(mean_r), np.inf, mean_r))
    ratios = ratios[order]
    configs_sorted = [configs[i] for i in order]

    n_cfg, n_inst = ratios.shape
    x = np.arange(n_cfg)
    total_width = 0.8
    bar_w = total_width / max(n_inst, 1)
    fig_w = max(6.0, 0.9 * n_cfg + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, 5.0))
    cmap = plt.get_cmap("tab10")
    for j, inst in enumerate(instances):
        offset = (j - (n_inst - 1) / 2) * bar_w
        ax.bar(x + offset, ratios[:, j], width=bar_w, color=cmap(j),
               label=inst, edgecolor="black", linewidth=0.3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0,
               alpha=0.7, label="best on instance")
    ax.set_xticks(x)
    ax.set_xticklabels(configs_sorted, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Final cost ÷ best on instance")
    ax.set_title(title)
    ax.set_ylim(bottom=0.9)
    ax.legend(loc="upper right", ncol=min(3, n_inst))
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


# ── per-case-study ─────────────────────────────────────────────────────────

def analyse_cs1(subset_k_per_instance: int = 3):
    runs_by_instance = load_case_study("CS1")
    configs = common_configs(runs_by_instance)
    if not configs:
        print("[CS1] no shared configs across instances; skipping")
        return None
    configs, instances, costs = cost_matrix(runs_by_instance, configs,
                                            metric="final_cost")
    ranks = rank_matrix(costs)

    print(f"\n=== CS1: {len(configs)} configs × {len(instances)} instances "
          f"(final cost) ===")
    for i, inst in enumerate(instances):
        col = [(ranks[r][i], configs[r]) for r in range(len(configs))
               if ranks[r][i] is not None]
        col.sort()
        print(f"  {inst:<16s} top-3: {[c for _, c in col[:3]]}")

    # CSV-only output (no PNG): the website renders the heatmap interactively.
    import csv
    csv_path = FIGS_DIR / "cs1_hp_grid_costs.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", *instances])
        for r, cfg in enumerate(configs):
            row = [cfg]
            for c in range(len(instances)):
                v = costs[r][c]
                row.append("" if v is None else f"{v:.6f}")
            w.writerow(row)
    print(f"\nWrote {csv_path}")

    # Preserve `subset` (the union of top-3 configs per instance) in the return
    # dict so the dormant `_write_takeaway` helper below stays callable if
    # someone re-enables it later.
    k_per = subset_k_per_instance
    subset = _subset_configs(configs, ranks, k_per=k_per)
    return {"configs": configs, "instances": instances, "ranks": ranks,
            "subset": subset}


def _write_takeaway(cs1):
    lines = ["# Experiment 1 — No Universal Winner (config × instance, CS1)",
             "",
             "**Claim:** The top-ranked PPO config (by **final** cost at the end",
             "of training) on one CS1 instance is not the top on others.",
             "Identifying robust hyperparameters therefore requires a benchmark",
             "*suite*, not a single instance.",
             "",
             "**What is plotted:** ranks and final-cost-relative-to-best-on-instance",
             "across all configs and a subset = the union of the top-3 configs on",
             "each instance. A relative-cost value of 2.0× means the config ends",
             "training at 2× the final cost of the best config on that instance.",
             ""]
    if cs1 is not None:
        lines += [f"- CS1: {len(cs1['configs'])} configs × "
                  f"{len(cs1['instances'])} instances. Subset: {cs1['subset']}"]
    lines += [
        "",
        "**Takeaway:** A config that finishes near-best on one instance can be",
        "multiples worse on another. Benchmarks for RL-for-OR must expose this",
        "per-instance variance rather than collapse to a single winner.",
    ]
    (ANALYSIS_DIR / "hyperparam_grid_12.md").write_text("\n".join(lines) + "\n")


def main():
    cs1 = analyse_cs1()
    _write_takeaway(cs1)
    print(f"Wrote {ANALYSIS_DIR}/hyperparam_grid_12.md")


if __name__ == "__main__":
    main()
