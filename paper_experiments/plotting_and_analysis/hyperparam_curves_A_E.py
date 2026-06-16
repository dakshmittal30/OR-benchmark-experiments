"""Experiment 2 — Training-curve view of sample efficiency (CS1).

Claim: PPO configs with indistinguishable final `cost_rate` can have very
different training trajectories. Reporting only final performance hides
large differences in sample efficiency.

We plot **training** cost per update — `hist.train_batch_cost_rate` vs
`hist.update_idx` — for a small set of representative configs on CS1
`mu21_k10_k10`. A light rolling mean is applied to reduce the per-batch
noise. No baselines are drawn.

Output (website-focused):
  - ``hyperparam_curves.{png,pdf}``  - smoothed eval-cost curves on the
    symmetric CS1 instance for the A-E configs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Data location (artifacts/ in-repo, or OR_BENCH_DATA_ROOT, or ./runs/).
from ._data_root import cs1_root as _cs1_root_fn, cs2_root as _cs2_root_fn  # noqa: E402
_CS1_ROOT = _cs1_root_fn()  # noqa: E402
_CS2_ROOT = _cs2_root_fn()  # noqa: E402



from . import paper_style  # noqa: E402
from .common import ANALYSIS_DIR, FIGS_DIR as _FIGS_ROOT, load_instance, CS1_INSTANCES  # noqa: E402

paper_style.apply()

# Flat output: figures land directly under paper_experiments/figures/.
FIGS_DIR = _FIGS_ROOT
FIGS_DIR.mkdir(exist_ok=True)


CS1_CHOICE = {
    "instance_name": "k10_k10",
    "instance_dir": CS1_INSTANCES["k10_k10"],
    "configs": [
        "relu_clip_decay",
        "hidden_128",
        "baseline",
        "epochs_1",
        "small_batch",
    ],
}

SMOOTH_WINDOW = 20


def _rolling_mean(ys, window):
    return paper_style.rolling_mean(ys, window)


def _train_curve(run):
    h = run.full_results.get("hist", {}) or {}
    ui = list(h.get("update_idx", []) or [])
    tc = list(h.get("train_batch_cost_rate", []) or [])
    return ui, tc


def _plot_train(case_label, choice, runs_by_cfg, wanted, out_path,
                 cutoff=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    cmap = plt.get_cmap("tab10")
    stats = []
    for i, cfg in enumerate(wanted):
        r = runs_by_cfg[cfg]
        ui, tc = _train_curve(r)
        if not ui:
            continue
        y = _rolling_mean(tc, SMOOTH_WINDOW)
        xs, ys = paper_style.cap_series(ui, y, cutoff)
        if not xs:
            continue
        ax.plot(xs, ys, color=cmap(i), linewidth=1.8, label=cfg)
        stats.append({"config": cfg,
                      "final_train_cost": float(ys[-1]) if len(ys) else None,
                      "updates": int(xs[-1]) if xs else None})
    ax.set_xlabel("PPO update")
    ax.set_ylabel(f"Training cost rate (rolling mean, window={SMOOTH_WINDOW})")
    cap = f" (≤ update {cutoff})" if cutoff is not None else ""
    ax.set_title(f"Exp 2 — {case_label} / {choice['instance_name']}: "
                 f"training curves{cap}")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)
    return stats


def _plot_eval(case_label, choice, runs_by_cfg, wanted, out_path,
                cutoff=None, smooth=None, clean=False):
    """``clean=True`` → paper-final styling: configs renamed "Config N",
    axis labels "Step" / "Cost Rate", larger fonts, no title."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    cmap = plt.get_cmap("tab10")
    for i, cfg in enumerate(wanted):
        r = runs_by_cfg[cfg]
        if not r.eval_updates:
            continue
        ys_raw = r.eval_costs
        if smooth and smooth > 1:
            ys_raw = paper_style.rolling_mean(ys_raw, smooth)
        xs, ys = paper_style.cap_series(r.eval_updates, ys_raw, cutoff)
        if not xs:
            continue
        lab = f"Config {chr(ord('A') + i)}" if clean else cfg
        ax.plot(xs, ys, color=cmap(i), linewidth=(2.4 if clean else 1.8),
                label=lab)
    if clean:
        ax.set_xlabel("Step", fontsize=22)
        ax.set_ylabel("Cost Rate", fontsize=22)
        ax.tick_params(axis="both", labelsize=17)
        ax.legend(loc="upper right", ncol=2, fontsize=15)
    else:
        ax.set_xlabel("PPO update")
        y_lbl = "Eval cost rate"
        if smooth and smooth > 1:
            y_lbl = f"Eval cost rate (rolling mean, window={smooth})"
        ax.set_ylabel(y_lbl)
        cap = f" (≤ update {cutoff})" if cutoff is not None else ""
        ax.set_title(f"Exp 2 — {case_label} / {choice['instance_name']}: "
                     f"eval curves{cap}")
        ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_case(case_label, choice, eval_out):
    """Produce a single smoothed eval-curves figure (the variant used on
    the website). Other variants from the upstream pipeline are dropped."""
    runs = load_instance(choice["instance_dir"], choice["instance_name"])
    runs_by_cfg = {r.config: r for r in runs}
    wanted = [c for c in choice["configs"] if c in runs_by_cfg]
    missing = [c for c in choice["configs"] if c not in runs_by_cfg]
    if missing:
        print(f"  [warn] missing configs: {missing}")
    if not wanted:
        print(f"  [skip] no usable configs for {case_label}")
        return None
    # Smoothed eval curves (window=5) - matches the website's hyperparam_curves.png.
    _plot_eval(case_label, choice, runs_by_cfg, wanted, eval_out,
                smooth=5, clean=True)
    # Lightweight train-cost stats for the print + takeaway.
    stats = []
    for cfg_name in wanted:
        r = runs_by_cfg[cfg_name]
        train_costs = r.full_results.get("hist", {}).get("train_batch_cost_rate", [])
        ups = r.full_results.get("hist", {}).get("update_idx", []) or list(range(len(train_costs)))
        stats.append({
            "config": cfg_name,
            "updates": ups[-1] if ups else 0,
            "final_train_cost": float(train_costs[-1]) if train_costs else None,
        })
    print(f"  [{case_label}] curves on {choice['instance_name']}:")
    for s in stats:
        fc = f"{s['final_train_cost']:.2f}" if s["final_train_cost"] is not None else "-"
        print(f"    {s['config']:<20s}  updates={s['updates']}  final_train_cost={fc}")
    return stats


def _write_takeaway(cs1_stats):
    lines = ["# Experiment 2 — Training curves / sample efficiency (CS1)",
             "",
             "**Claim:** Configs with indistinguishable final cost can have",
             "dramatically different training trajectories. Reporting only the",
             "final number hides large differences in sample efficiency.",
             "",
             "**Plot:** training cost (`hist.train_batch_cost_rate`) per PPO",
             "update on CS1 `mu21_k10_k10`, lightly smoothed. No baselines;",
             "the figure is purely about how the cost evolves during training.",
             ""]
    if cs1_stats:
        for s in cs1_stats:
            fc = f"{s['final_train_cost']:.2f}" if s["final_train_cost"] is not None else "—"
            lines.append(f"- `{s['config']}`: {s['updates']} updates, "
                         f"final training cost = {fc}")
        lines.append("")
    lines += [
        "**Takeaway:** Training curves expose sample-efficiency differences",
        "that a final-performance leaderboard cannot. Evaluation protocols",
        "must report full training/learning curves, not just endpoints.",
    ]
    (ANALYSIS_DIR / "hyperparam_curves.md").write_text("\n".join(lines) + "\n")


def main():
    print("=== Hyperparameter curves on CS1 (A-E configs) ===")
    cs1_stats = _plot_case("CS1", CS1_CHOICE,
                           FIGS_DIR / "hyperparam_curves.png")
    _write_takeaway(cs1_stats)
    print(f"\nWrote {FIGS_DIR}/hyperparam_curves.{{png,pdf}}")
    print(f"Wrote {ANALYSIS_DIR}/hyperparam_curves.md")


if __name__ == "__main__":
    main()
