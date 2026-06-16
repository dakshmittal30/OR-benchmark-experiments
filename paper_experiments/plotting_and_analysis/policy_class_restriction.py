"""Experiment 6 — PPO with the structural policy-class interface vs without it,
side by side on Case Study 1 and Case Study 2 (setting2_normal).

For each case study we take the best PPO config (lowest min-over-training eval
cost) from two sweeps:

  • "masked + work-cons."   — PPO trained against the structural interface the
    benchmark exposes: an *idle/feasibility action mask* (`valid_action_mask`,
    enforced in both rollout sampling and the PPO loss via `mask_logits`) plus
    *work-conservation* (the server may not idle when feasible work exists).
  • "no mask, no work-cons." — PPO trained on the raw softmax-over-all-actions
    policy class: the mask is the identity and idling is always allowed.

  CS1  — 2-class single-server queue with wait-dependent slowdown, instance
         `mu21_k10_k10`.
         masked  : cs1/results/sweep_results_respective_slow_mu21_k10_k10/*
         no-mask : cs1/results/sweep_results_no_mask_no_workcons_mu21_k10_k10/*
         researcher baselines: Random, static c·μ, reverse c·μ.

  CS2  — N-network, setting2_normal (T=1500).
         masked  : cs2/results/results_cs2_setting2_normal_T1500_algo_compare/ppo/*
                 ∪ cs2/results/results_cs2_setting2_normal_T1500_ppo_setA_sweep/ppo/*
         no-mask : cs2/results/results_cs2_setting2_normal_T1500_ppo_no_mask_no_workcons/*
         DP optimal = 30.78; researcher baseline: affine threshold.

Output (website-focused):
  - ``masking.{png,pdf}``  - 2-panel best-eval comparison (CS1 + CS2 side-by-side).

The upstream pipeline also produced smoothed/step100/all-configs/top-bottom
variants + a summary CSV + takeaway markdown; those are intentionally not
generated here since the website uses only the single 2-panel image.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Data location (artifacts/ in-repo, or OR_BENCH_DATA_ROOT, or ./runs/).
from ._data_root import cs1_root as _cs1_root_fn, cs2_root as _cs2_root_fn  # noqa: E402
_CS1_ROOT = _cs1_root_fn()  # noqa: E402
_CS2_ROOT = _cs2_root_fn()  # noqa: E402



from . import paper_style  # noqa: E402
from .common import ANALYSIS_DIR, FIGS_DIR as _FIGS_ROOT  # noqa: E402

paper_style.apply()

# Flat output: figures land directly under paper_experiments/figures/.
FIGS_DIR = _FIGS_ROOT
FIGS_DIR.mkdir(parents=True, exist_ok=True)

CS1 = _CS1_ROOT
CS2 = _CS2_ROOT
# The DP .npz lives under cs2/dp_policies/ (separate tier from cs2/results/).
DP_OPT_NPZ = CS2.parent / "dp_policies" / "n_model_dp_l1_0.9_l2_0.8_mu1_1.0_mu2_1.0_mu3_1.0_h1_10.0_h2_1.0_results.npz"

MASKED_COLOR = "tab:blue"
NOMASK_COLOR = "tab:purple"

# Four-way palette for the top/bottom × variant figure. Masked = blue family,
# no-mask = orange family; within a family the darker shade is the top configs.
# The four are differentiable, yet the two masked share a hue and the two
# no-mask share a hue.
TOPBOTTOM_COLORS = {
    ("masked", "top"):    "#08519c",   # dark blue
    ("masked", "bottom"): "#9ecae1",   # light blue
    ("nomask", "top"):    "#a63603",   # dark orange
    ("nomask", "bottom"): "#fdae6b",   # light orange
}

# Short descriptive panel titles (replace the bare CS1 / CS2 keys).
PANEL_TITLES = {"cs1": "Slowdown queue", "cs2": "N-network"}


# ── data model ──────────────────────────────────────────────────────────────

def _load_json(run_dir: Path):
    for fn in ("results.json", "results_interim.json"):
        p = run_dir / fn
        if p.exists():
            try:
                return json.load(open(p))
            except Exception:
                pass
    return None


def _eval_curve(d: dict):
    """(update_idx, eval_cost_rate) from a results.json hist block."""
    h = d.get("hist") or {}
    xs = h.get("eval_update_idx") or []
    ys = h.get("eval_cost_rate") or []
    n = min(len(xs), len(ys))
    return [float(v) for v in xs[:n]], [float(v) for v in ys[:n]]


def _train_curve(d: dict):
    """(update_idx, train_batch_cost_rate) from a results.json hist block."""
    h = d.get("hist") or {}
    xs = h.get("update_idx") or []
    ys = h.get("train_batch_cost_rate") or []
    n = min(len(xs), len(ys))
    return [float(v) for v in xs[:n]], [float(v) for v in ys[:n]]


def _scan_variant(dirs, *, only_dirs=None, exclude_prefixes=()):
    """Return list of dicts {name, eval_x, eval_y, min_eval, baselines} for
    every config dir under `dirs` that has a usable results json with eval
    data. `dirs` is a Path or list of Paths (pooled). `only_dirs`, if given,
    restricts to those config-dir names."""
    if isinstance(dirs, (str, Path)):
        dirs = [Path(dirs)]
    out = []
    seen = set()
    for root in dirs:
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            name = sub.name
            if only_dirs is not None and name not in only_dirs:
                continue
            if any(name.startswith(p) for p in exclude_prefixes):
                continue
            if name in seen:
                continue
            d = _load_json(sub)
            if not d:
                continue
            xs, ys = _eval_curve(d)
            if not ys:
                continue
            txs, tys = _train_curve(d)
            seen.add(name)
            out.append(dict(
                name=name,
                eval_x=xs, eval_y=ys,
                train_x=txs, train_y=tys,
                min_eval=float(min(ys)),
                latest_eval=float(ys[-1]),
                last_update=int(xs[-1]) if xs else 0,
                baselines={k: float(v.get("cost_rate"))
                           for k, v in (d.get("baselines") or {}).items()
                           if isinstance(v, dict) and v.get("cost_rate") is not None},
            ))
    out.sort(key=lambda r: r["min_eval"])
    return out


def _best(runs):
    return runs[0] if runs else None


def _pick(runs, force_name=None):
    """Return (run, is_forced). If `force_name` is given and present in `runs`,
    return that run; otherwise fall back to the min-eval run."""
    if force_name:
        for r in runs:
            if r["name"] == force_name:
                return r, True
    return (_best(runs), False)


def _load_dp_optimal():
    try:
        z = np.load(DP_OPT_NPZ)
        for k in ("avg_cost_opt", "avg_cost", "opt_cost"):
            if k in z:
                return float(z[k])
    except Exception:
        pass
    return None


# ── case-study definitions ──────────────────────────────────────────────────

CASES = [
    dict(
        key="cs1",
        title="CS1 — wait-dependent slowdown  (instance mu21_k10_k10)",
        xlabel="PPO update",
        masked_dirs=[CS1 / "sweep_results_respective_slow_mu21_k10_k10"],
        # the hp_grid_* dirs in the masked sweep only have interim/partial data
        masked_exclude=("hp_grid_",),
        nomask_dirs=[CS1 / "sweep_results_no_mask_no_workcons_mu21_k10_k10"],
        nomask_exclude=(),
        # highlight these specific configs (same ones used in the policy-map
        # comparison) instead of auto-picking the min-eval config:
        masked_force="baseline",
        nomask_force="hp_grid_07",
        dp_opt=None,
        # baseline name → key in the json baselines block
        baseline_keys={"Random": "random", "static c·μ": "cmu", "reverse c·μ": "rev_cmu"},
        ref_baseline=("reverse c·μ", "rev_cmu"),
    ),
    dict(
        key="cs2",
        title="CS2 — N-network, setting2_normal  (T=1500)",
        xlabel="PPO update",
        masked_dirs=[CS2 / "results_cs2_setting2_normal_T1500_algo_compare" / "ppo",
                     CS2 / "results_cs2_setting2_normal_T1500_ppo_setA_sweep" / "ppo"],
        masked_exclude=(),
        nomask_dirs=[CS2 / "results_cs2_setting2_normal_T1500_ppo_no_mask_no_workcons"],
        nomask_exclude=(),
        dp_opt="DP",   # filled at runtime
        baseline_keys={"Random": "random", "Q2 priority": "q2_priority",
                       "affine threshold": "affine_threshold"},
        ref_baseline=("affine threshold", "affine_threshold"),
    ),
]


def _collect():
    dp_opt = _load_dp_optimal()
    cases = []
    for spec in CASES:
        masked = _scan_variant(spec["masked_dirs"], exclude_prefixes=spec["masked_exclude"])
        nomask = _scan_variant(spec["nomask_dirs"], exclude_prefixes=spec["nomask_exclude"])
        # gather researcher baselines from whichever run carries them
        base_vals = {}
        for r in (masked + nomask):
            for nm, key in spec["baseline_keys"].items():
                if nm not in base_vals and key in r["baselines"]:
                    base_vals[nm] = r["baselines"][key]
        dp = dp_opt if spec["dp_opt"] == "DP" else spec["dp_opt"]
        m_pick, m_forced = _pick(masked, spec.get("masked_force"))
        n_pick, n_forced = _pick(nomask, spec.get("nomask_force"))
        cases.append(dict(spec=spec, masked=masked, nomask=nomask,
                          masked_pick=m_pick, masked_forced=m_forced,
                          nomask_pick=n_pick, nomask_forced=n_forced,
                          base_vals=base_vals, dp=dp))
    return cases, dp_opt


# ── plots ───────────────────────────────────────────────────────────────────

def _drop_pretrain(xs, ys):
    """Drop the pre-training eval at update 0 (an untrained-policy outlier that
    otherwise dominates the y-axis)."""
    out_x, out_y = [], []
    for x, y in zip(xs, ys):
        if x <= 0:
            continue
        out_x.append(x)
        out_y.append(y)
    return (out_x, out_y) if out_x else (list(xs), list(ys))


def _auto_ylim(c):
    """A y-window that keeps the converged region readable: floor a touch
    below the highlighted/best min-eval; ceiling a few × that (also covers the
    cheaper reference baselines). Off-scale baselines stay in the legend only."""
    floors = [r["min_eval"] for r in (c["masked"] + c["nomask"])]
    for r in (c.get("masked_pick"), c.get("nomask_pick")):
        if r:
            floors.append(r["min_eval"])
    if not floors:
        return None
    f = min(floors)
    hi = max(1.7 * f, f + 12.0)
    rb_name, _ = c["spec"]["ref_baseline"]
    rb = c["base_vals"].get(rb_name)
    if rb is not None and rb <= 1.9 * f:
        hi = max(hi, 1.12 * rb)
    return (0.92 * f, hi)


def _plot_2panel_best(cases, out_path, *, smoothed=False, cutoff=None, clip=True):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, c in zip(axes, cases):
        spec = c["spec"]
        for runs, pick, forced, color, lab in (
                (c["masked"], c["masked_pick"], c["masked_forced"],
                 MASKED_COLOR, "PPO (masked + work-cons.)"),
                (c["nomask"], c["nomask_pick"], c["nomask_forced"],
                 NOMASK_COLOR, "PPO (no mask, no work-cons.)")):
            b = pick
            if b is None:
                continue
            xs, ys = _drop_pretrain(b["eval_x"], b["eval_y"])
            xs, ys = paper_style.cap_series(xs, ys, cutoff)
            if not ys:
                continue
            if smoothed:
                ys = paper_style.rolling_mean(ys, 5).tolist()
            sb = _best(runs)
            if forced and sb is not None and sb["name"] != b["name"]:
                note = f"shown [{b['name']}] (min {b['min_eval']:.2f}); sweep-best [{sb['name']}] {sb['min_eval']:.2f} of {len(runs)}"
            else:
                note = f"[{b['name']}]  best of {len(runs)} (min {b['min_eval']:.2f})"
            ax.plot(xs, ys, "-o", color=color, linewidth=1.8, markersize=3,
                    label=f"{lab}  {note}")
        # references
        if c["dp"] is not None:
            ax.axhline(c["dp"], color="black", linestyle="--", linewidth=1.4,
                       alpha=0.85, label=f"DP optimal = {c['dp']:.2f}")
        rb_name, _ = spec["ref_baseline"]
        if rb_name in c["base_vals"]:
            ax.axhline(c["base_vals"][rb_name], color="tab:red", linestyle=":",
                       linewidth=1.6, alpha=0.8,
                       label=f"{rb_name} = {c['base_vals'][rb_name]:.2f}")
        if clip:
            yl = _auto_ylim(c)
            if yl:
                ax.set_ylim(*yl)
        ax.set_title(spec["title"])
        ax.set_xlabel(spec["xlabel"])
        ax.set_ylabel("Eval cost rate" + (" (rolling mean, w=5)" if smoothed else ""))
        ax.legend(loc="best", fontsize=8)
    sup = "Exp 6 — PPO with vs without the structural policy-class interface (idle mask + work-conservation)"
    if cutoff is not None:
        sup += f"   (≤ update {int(cutoff)})"
    if not clip:
        sup += "   (full y-range)"
    fig.suptitle(sup, y=1.02, fontsize=12)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_2panel_all(cases, out_path, *, smoothed=False, cutoff=None, clip=True):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, c in zip(axes, cases):
        spec = c["spec"]
        for runs, base_color, lab in ((c["masked"], MASKED_COLOR, "masked + work-cons."),
                                      (c["nomask"], NOMASK_COLOR, "no mask, no work-cons.")):
            if not runs:
                continue
            shades = paper_style.shade_colors(base_color, len(runs))
            for r, col in zip(runs, shades):
                xs, ys = _drop_pretrain(r["eval_x"], r["eval_y"])
                xs, ys = paper_style.cap_series(xs, ys, cutoff)
                if not ys:
                    continue
                if smoothed:
                    ys = paper_style.rolling_mean(ys, 5).tolist()
                ax.plot(xs, ys, "-", color=col, linewidth=1.2, alpha=0.85)
            # one proxy handle per variant (darkest shade)
            ax.plot([], [], "-", color=shades[-1], linewidth=2.0,
                    label=f"{lab}  ({len(runs)} configs)")
        if c["dp"] is not None:
            ax.axhline(c["dp"], color="black", linestyle="--", linewidth=1.4,
                       alpha=0.85, label=f"DP optimal = {c['dp']:.2f}")
        rb_name, _ = spec["ref_baseline"]
        if rb_name in c["base_vals"]:
            ax.axhline(c["base_vals"][rb_name], color="tab:red", linestyle=":",
                       linewidth=1.6, alpha=0.8,
                       label=f"{rb_name} = {c['base_vals'][rb_name]:.2f}")
        if clip:
            yl = _auto_ylim(c)
            if yl:
                ax.set_ylim(*yl)
        ax.set_title(spec["title"])
        ax.set_xlabel(spec["xlabel"])
        ax.set_ylabel("Eval cost rate" + (" (rolling mean, w=5)" if smoothed else ""))
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Exp 6 — all PPO configs: structural interface vs none", y=1.02, fontsize=12)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_2panel_subset(cases, out_path, *, which="top", n=5,
                        smoothed=False, cutoff=None, clip=True):
    """Per case study, draw only the `n` best (`which="top"`) or `n` worst
    (`which="bottom"`) configs of each variant, one labelled curve per config.
    Lets you compare the leading vs. trailing parts of each sweep without the
    clutter of the full `_plot_2panel_all` figure."""
    assert which in ("top", "bottom")
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
    for ax, c in zip(axes, cases):
        spec = c["spec"]
        for runs, base_color, lab in ((c["masked"], MASKED_COLOR, "masked + work-cons."),
                                      (c["nomask"], NOMASK_COLOR, "no mask, no work-cons.")):
            if not runs:
                continue
            sel = runs[:n] if which == "top" else runs[-n:][::-1]   # best → worst
            shades = paper_style.shade_colors(base_color, max(len(sel), 2))
            for r, col in zip(sel, shades):
                xs, ys = _drop_pretrain(r["eval_x"], r["eval_y"])
                xs, ys = paper_style.cap_series(xs, ys, cutoff)
                if not ys:
                    continue
                if smoothed:
                    ys = paper_style.rolling_mean(ys, 5).tolist()
                ax.plot(xs, ys, "-o", color=col, linewidth=1.5, markersize=2.5, alpha=0.95,
                        label=f"[{lab[:6]}…] {r['name']}  (min {r['min_eval']:.2f})")
        if c["dp"] is not None:
            ax.axhline(c["dp"], color="black", linestyle="--", linewidth=1.4,
                       alpha=0.85, label=f"DP optimal = {c['dp']:.2f}")
        rb_name, _ = spec["ref_baseline"]
        if rb_name in c["base_vals"]:
            ax.axhline(c["base_vals"][rb_name], color="tab:red", linestyle=":",
                       linewidth=1.6, alpha=0.8,
                       label=f"{rb_name} = {c['base_vals'][rb_name]:.2f}")
        if clip:
            yl = _auto_ylim(c)
            if yl:
                ax.set_ylim(*yl)
        ax.set_title(spec["title"])
        ax.set_xlabel(spec["xlabel"])
        ax.set_ylabel("Eval cost rate" + (" (rolling mean, w=5)" if smoothed else ""))
        ax.legend(loc="best", fontsize=7, ncol=2)
    word = f"top {n}" if which == "top" else f"bottom {n}"
    sup = f"Exp 6 — PPO with vs without structural interface: {word} configs per variant"
    if cutoff is not None:
        sup += f"   (≤ update {int(cutoff)})"
    fig.suptitle(sup, y=1.02, fontsize=12)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_2panel_top_bottom(cases, out_path, *, n=2, metric="eval",
                            smoothed=True, smooth_window=5, cutoff=200):
    """One figure: the top-`n` and bottom-`n` configs of each variant, per case
    study. Four color groups (masked/no-mask × top/bottom): masked groups share
    a blue family, no-mask groups an orange family — see TOPBOTTOM_COLORS.

    `metric` selects which curve to draw: "eval" (eval cost rate) or "train"
    (per-update training batch cost rate). Configs are ranked into top/bottom
    by min eval cost either way; `metric` only changes the plotted curve.
    """
    xkey, ykey = (("eval_x", "eval_y") if metric == "eval"
                  else ("train_x", "train_y"))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))
    for ax, c in zip(axes, cases):
        spec = c["spec"]
        for vkey, runs, vlab in (("masked", c["masked"], "work conserving"),
                                 ("nomask", c["nomask"], "non work conserving")):
            if not runs:
                continue
            for gkey, sel in (("top", runs[:n]), ("bottom", runs[-n:])):
                color = TOPBOTTOM_COLORS[(vkey, gkey)]
                drawn = False
                for r in sel:
                    xs, ys = _drop_pretrain(r[xkey], r[ykey])
                    xs, ys = paper_style.cap_series(xs, ys, cutoff)
                    if not ys:
                        continue
                    if smoothed:
                        ys = paper_style.rolling_mean(ys, smooth_window).tolist()
                    ax.plot(xs, ys, "-", color=color, linewidth=2.4)
                    drawn = True
                if drawn:
                    ax.plot([], [], "-", color=color, linewidth=3.4,
                            label=f"{vlab} ({gkey} {n})")
        ax.set_title(PANEL_TITLES.get(spec["key"], spec["key"].upper()), fontsize=24)
        ax.set_xlabel("Step", fontsize=22)
        ax.set_ylabel("Cost rate", fontsize=22)
        ax.tick_params(axis="both", labelsize=17)
        ax.legend(loc="upper right", fontsize=15)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


# ── outputs ─────────────────────────────────────────────────────────────────

def _write_csv(cases, out_path):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "variant", "shown_config", "is_forced", "sweep_best_config",
                    "n_configs", "shown_min_eval", "shown_latest_eval", "shown_last_update",
                    "sweep_best_min_eval", "dp_optimal"])
        for c in cases:
            for runs, pick, forced, vlab in (
                    (c["masked"], c["masked_pick"], c["masked_forced"], "masked+workcons"),
                    (c["nomask"], c["nomask_pick"], c["nomask_forced"], "no_mask_no_workcons")):
                if pick is None:
                    continue
                sb = _best(runs)
                w.writerow([c["spec"]["key"], vlab, pick["name"], int(bool(forced)),
                            sb["name"] if sb else "", len(runs),
                            f"{pick['min_eval']:.4f}", f"{pick['latest_eval']:.4f}",
                            pick["last_update"],
                            f"{sb['min_eval']:.4f}" if sb else "",
                            c["dp"] if c["dp"] is not None else ""])


def _write_takeaway(cases, dp_opt, out_path):
    L = []
    L.append("# Experiment 6 — structural policy-class interface vs none (PPO)\n")
    L.append("**Setup.** For each case study, one PPO config is highlighted from each")
    L.append("of two sweeps (CS1 uses the same two configs as the policy-map comparison —")
    L.append("`baseline` masked vs `hp_grid_07` no-mask; CS2 uses each sweep's min-over-")
    L.append("training-eval config): one trained against the")
    L.append("benchmark's structural interface — an idle/feasibility *action mask*")
    L.append("(`valid_action_mask`, enforced in both rollout and the PPO loss) plus")
    L.append("*work-conservation* (no idling when feasible work exists) — and one")
    L.append("trained on the raw softmax-over-all-actions policy class (mask = identity,")
    L.append("idling always allowed). Curves are eval cost rate (greedy policy in the")
    L.append("real env) vs PPO update; full extent, no common-budget truncation.\n")
    if dp_opt is not None:
        L.append(f"**CS2 DP optimal** (infinite-horizon avg cost): **{dp_opt:.2f}**.\n")

    def _line(tag, runs, pick, forced):
        if pick is None:
            return None
        sb = _best(runs)
        s = (f"- **{tag}**: `{pick['name']}` → min eval = {pick['min_eval']:.2f} "
             f"(latest {pick['latest_eval']:.2f}, {pick['last_update']} updates)")
        if forced and sb is not None and sb["name"] != pick["name"]:
            s += f"  — *shown to match the policy-map comparison*; sweep-best of {len(runs)} is `{sb['name']}` ({sb['min_eval']:.2f})."
        else:
            s += f"  — best of {len(runs)} configs."
        return s

    for c in cases:
        spec = c["spec"]
        pm, pn = c["masked_pick"], c["nomask_pick"]
        L.append(f"## {spec['title']}")
        for ln in (_line("masked + work-cons.", c["masked"], pm, c["masked_forced"]),
                   _line("no mask, no work-cons.", c["nomask"], pn, c["nomask_forced"])):
            if ln:
                L.append(ln)
        if pm and pn:
            diff = pn["min_eval"] - pm["min_eval"]
            who = "no-mask/no-workcons is lower" if diff < 0 else "masked is lower"
            L.append(f"- Δ(no-mask − masked) on shown-config min eval = {diff:+.2f}  ({who}).")
        if c["base_vals"]:
            bl = ", ".join(f"{k} = {v:.2f}" for k, v in c["base_vals"].items())
            L.append(f"- Researcher baselines: {bl}.")
        L.append("")
    L.append("**Takeaway.** Whether exposing structure (mask + work-conservation)")
    L.append("helps or hurts is *not visible from a single config or a single")
    L.append("setup*. On CS1 the two policy-map configs (`baseline` vs `hp_grid_07`)")
    L.append("converge to ~31 either way — yet across the full sweep the unconstrained")
    L.append("side reaches a lower minimum (25.6 vs 29.7), and the masked and")
    L.append("unconstrained runs settle on visibly different switching curves at")
    L.append("equal cost. On CS2 the masked sweep is far less stable across")
    L.append("hyperparameters than the unconstrained one. A benchmark must therefore")
    L.append("(i) specify the policy-class contract as part of the interface and")
    L.append("(ii) report results across configs *and* with/without the structure —")
    L.append("structure-aware (and structure-robust) RL for OR is an open direction.\n")
    out_path.write_text("\n".join(L))


def main():
    print("=== Exp 6 — PPO masking / work-conservation ablation (2-panel) ===")
    cases, dp_opt = _collect()
    for c in cases:
        spec = c["spec"]
        print(f"\n{spec['title']}")
        for runs, pick, forced, vlab in (
                (c["masked"], c["masked_pick"], c["masked_forced"], "masked+workcons"),
                (c["nomask"], c["nomask_pick"], c["nomask_forced"], "no_mask_no_workcons")):
            if pick is None:
                print(f"  {vlab:<22s} : (no usable runs)")
                continue
            sb = _best(runs)
            extra = ""
            if forced and sb and sb["name"] != pick["name"]:
                extra = f"  [forced; sweep-best={sb['name']} {sb['min_eval']:.2f}]"
            print(f"  {vlab:<22s} : shown = {pick['name']} (min {pick['min_eval']:.2f}, "
                  f"latest {pick['latest_eval']:.2f}, {pick['last_update']} upd) — of {len(runs)} configs{extra}")
        if c["base_vals"]:
            print("  baselines:", ", ".join(f"{k}={v:.2f}" for k, v in c["base_vals"].items()))
        if c["dp"] is not None:
            print(f"  DP optimal = {c['dp']:.2f}")

    # Website figure: 2-panel best-eval plot.
    _plot_2panel_best(cases, FIGS_DIR / "masking.png",
                      smoothed=False, cutoff=None)
    _write_csv(cases, ANALYSIS_DIR / "masking_summary.csv")
    _write_takeaway(cases, dp_opt, ANALYSIS_DIR / "masking.md")
    print(f"\nWrote {FIGS_DIR}/masking.{{png,pdf}}")
    print(f"Wrote {ANALYSIS_DIR}/masking.md + masking_summary.csv")


if __name__ == "__main__":
    main()
