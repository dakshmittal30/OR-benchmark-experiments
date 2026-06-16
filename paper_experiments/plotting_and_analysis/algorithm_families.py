"""Experiment 5 — CS2 / setting2_normal at T=5000 (long-horizon).

Overlays:
  - PPO best                    — older `setA_*` sweep at T=5000
  - Pathwise (qtorch sweep best) — external/QueueTorch/loss/*ppg_softmax_matched_*
                                    (PPO-matched architecture: 4 Linear layers,
                                    width 64; train_T = test_T = 17000 events
                                    ≈ T=5000 sec)
  - REINFORCE (batch-mean baseline) / REINFORCE (no baseline) — T=5000 sweep
                                    (partial: only the b=10 configs done so far)
  - DP optimal                   — true infinite-horizon avg cost from npz

Output (website-focused):
  - ``algo_compare.{png,pdf}``  - smoothed eval-cost curves for the 4 algorithm
    families (PPO, pathwise, REINFORCE with/without baseline) plus the DP
    optimum reference line.

The upstream pipeline also produced anchored / step-100 / running-min / all-
configs-overlay variants + a summary CSV + takeaway markdown; the helpers
remain in this module but are no longer wired into ``main``.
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

# Repo root, computed relative to this file:
#   <repo>/paper_experiments/plotting_and_analysis/algorithm_families.py
#   parents[0]=plotting_and_analysis, [1]=paper_experiments, [2]=<repo>
REPO_ROOT = Path(__file__).resolve().parents[2]

# Flat output: figures land directly under paper_experiments/figures/.
FIGS_DIR = _FIGS_ROOT
FIGS_DIR.mkdir(parents=True, exist_ok=True)

CS2_ROOT = _CS2_ROOT
QTORCH_LOSS_DIR = REPO_ROOT / "external" / "QueueTorch" / "loss"

# DP optimal — same as T=1500 since the DP value depends only on (λ, μ, h).
# The DP .npz is in the in-repo cs2/dp_policies/ tier (not under cs2/results/).
# CS2_ROOT = data_root()/cs2/results, so CS2_ROOT.parent = data_root()/cs2.
DP_OPT_NPZ = CS2_ROOT.parent / "dp_policies" / "n_model_dp_l1_0.9_l2_0.8_mu1_1.0_mu2_1.0_mu3_1.0_h1_10.0_h2_1.0_results.npz"

# Source registry. PPO uses interim-json (older setA_* runs); qtorch glob
# matches the PPO-matched-architecture sweep (no T1500 in name).
ALGOS = [
    ("PPO",
     "tab:blue",
     CS2_ROOT / "results_cs2_setting2_normal_lam0.90-0.80_mu1-1-1_T5000" / "ppo",
     "train_batch_cost_rate",
     "json_dir"),
    ("Pathwise (qtorch, PPO-matched net)",
     "tab:purple",
     QTORCH_LOSS_DIR,
     "train_loss",
     "qtorch_glob"),
    ("REINFORCE (batch baseline)",
     "tab:green",
     CS2_ROOT / "results_cs2_setting2_normal_T5000_algo_compare" / "reinforce_batch_mean",
     "train_cost_rate",
     "json_dir"),
    ("REINFORCE (no baseline)",
     "tab:red",
     CS2_ROOT / "results_cs2_setting2_normal_T5000_algo_compare" / "reinforce_no_baseline",
     "train_cost_rate",
     "json_dir"),
]
# Matched-architecture qtorch sweep for T=5000 (the un-prefixed variant; the
# "_T1500_" exclusion in _pick_best_qtorch keeps it disjoint from T=1500).
QTORCH_GLOB = "cs2_setting2_normal_ppg_softmax_matched_*.json"

# Standardized qtorch config used as "best pathwise" for T=5000 plots.
# Smoothest of the matched sweep: lr=1e-3, τ=0.10, b=1 — std over last 30
# epochs = 0.36, monotone convergence; min=30.51, final=31.17.
# Set to None to revert to auto-pick by min final test_loss.
FORCED_QTORCH_CONFIG = "ppg_softmax_matched_lr1e3_t010_b1"

# Standardized PPO config used as "best PPO" for T=5000 plots. setA_conservative
# has the lowest eval (min 30.73, last 30.85 — basically at the DP optimum) with
# a clean flat tail. Set to None to revert to auto-pick (lowest running-min eval).
FORCED_PPO_CONFIG = "setA_conservative"

# Standardized REINFORCE configs to plot (overrides the auto-pick by min eval).
FORCED_REINFORCE_CONFIG = {
    "REINFORCE (batch baseline)": "rb_grid_07",   # lr=1e-3, b=10
    "REINFORCE (no baseline)": "rnb_grid_04",     # lr=5e-4, b=10
}

SMOOTH_WINDOW = 20

# Clean (paper-final) display names + darker, broader curve colors.
CLEAN_LABELS = {
    "PPO": "PPO",
    "Pathwise (qtorch, PPO-matched net)": "Pathwise",
    "REINFORCE (batch baseline)": "Reinforce (baseline: batch mean)",
    "REINFORCE (no baseline)": "Reinforce (no baseline)",
}
# Okabe-Ito-style palette: distinct hues + varied lightness, easy to tell apart.
CLEAN_COLORS = {
    "PPO": "#0072B2",                              # blue (medium-dark)
    "Pathwise (qtorch, PPO-matched net)": "#E69F00",  # gold/orange (light)
    "REINFORCE (batch baseline)": "#009E73",       # green (medium)
    "REINFORCE (no baseline)": "#D55E00",          # vermillion (dark warm)
}


# ── loaders ────────────────────────────────────────────────────────────────

def _load_run(run_dir: Path) -> dict | None:
    """Prefer results.json; fall back to results_interim.json."""
    for fn in ("results.json", "results_interim.json"):
        p = run_dir / fn
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                continue
    return None


def _pick_best_jsondir(algo_root: Path, forced: str | None = None):
    """Return (run_dict, name) for a config in a directory.

    If `forced` is given, return that exact sub-directory's results. Otherwise
    return the lowest-best_eval config (running-min over the eval trace,
    robust to PPO endpoint noise).
    """
    if not algo_root.exists():
        return None, None
    if forced is not None:
        sub = algo_root / forced
        if sub.is_dir():
            d = _load_run(sub)
            if d is not None and (d.get("hist", {}) or {}).get("eval_cost_rate"):
                return d, sub.name
        # fall through to auto-pick if forced dir missing/empty
    best = (float("inf"), None, None)
    for sub in sorted(algo_root.iterdir()):
        if not sub.is_dir():
            continue
        d = _load_run(sub)
        if d is None:
            continue
        h = d.get("hist", {}) or {}
        ec = h.get("eval_cost_rate", [])
        if not ec:
            continue
        score = float(min(ec))
        if score < best[0]:
            best = (score, d, sub.name)
    return best[1], best[2]


def _pick_best_qtorch(loss_dir: Path, glob: str,
                       forced: str | None = FORCED_QTORCH_CONFIG):
    """Pick the qtorch config to treat as 'best'.

    If `forced` is given, return the file whose stem ends with `forced`
    (e.g. 'ppg_softmax_lr3e4_t010_b1'). Otherwise (or if not found) fall
    back to lowest-final-test_loss. T=1500 files are always excluded.
    """
    if not loss_dir.exists():
        return None, None
    if forced is not None:
        for path in sorted(loss_dir.glob(glob)):
            if "_T1500_" in path.name:
                continue
            if not path.stem.endswith(forced):
                continue
            try:
                history = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if not history:
                continue
            stem = path.stem
            for pref in ("cs2_setting2_normal_",):
                if stem.startswith(pref):
                    stem = stem[len(pref):]
            return history, stem
    best = (float("inf"), None, None)
    for path in sorted(loss_dir.glob(glob)):
        if "_T1500_" in path.name:
            continue                           # exclude T=1500 sweep
        try:
            history = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if not history:
            continue
        last_test = history[-1].get("test_loss")
        if last_test is None:
            continue
        if float(last_test) < best[0]:
            stem = path.stem
            for pref in ("cs2_setting2_normal_",):
                if stem.startswith(pref):
                    stem = stem[len(pref):]
            best = (float(last_test), history, stem)
    return best[1], best[2]


def _qtorch_hp_label(stem: str) -> str:
    parts = []
    for tok in stem.split("_"):
        if tok.startswith("lr"):
            mantissa = tok[2:]
            if "e" in mantissa:
                a, b = mantissa.split("e")
                parts.append(f"lr={int(a):d}e-{int(b):d}")
            else:
                parts.append(f"lr={mantissa}")
        elif tok.startswith("t") and tok[1:].isdigit():
            n = int(tok[1:])
            parts.append(f"env_temp={n/100:.2f}")
        elif tok.startswith("b") and tok[1:].isdigit():
            parts.append(f"batch={int(tok[1:])}")
    return ", ".join(parts)


def _fmt_hp(d):
    """Compact HP label from a results dict (PPO uses ppo_config.lr_policy /
    episodes_per_batch; REINFORCE uses top-level lr / batch_episodes)."""
    parts = []
    have = lambda k: any(p.startswith(k + "=") for p in parts)
    cfg = d.get("ppo_config", {}) or {}
    # PPO fields
    for src in (d, cfg):
        for k_short, k_long in (("lr", "lr_policy"),
                                  ("clip", "clip_ratio"),
                                  ("ep/b", "episodes_per_batch")):
            if k_long in src and not have(k_short):
                v = src[k_long]
                if v is None:
                    continue
                if k_short == "lr":
                    parts.append(f"lr={float(v):.0e}")
                elif k_short == "clip":
                    parts.append(f"clip={float(v):.2f}")
                else:
                    parts.append(f"ep/b={int(v)}")
    # REINFORCE fields (top-level)
    if "lr" in d and not have("lr"):
        parts.insert(0, f"lr={float(d['lr']):.0e}")
    if "batch_episodes" in d and not have("b"):
        parts.append(f"b={int(d['batch_episodes'])}")
    return ", ".join(parts)


def _load_dp_optimal() -> float | None:
    if not DP_OPT_NPZ.exists():
        return None
    try:
        d = np.load(DP_OPT_NPZ, allow_pickle=True)
        return float(d["avg_cost_opt"].item())
    except Exception:
        return None


# ── core ───────────────────────────────────────────────────────────────────

def _truncate(xs, ys, cutoff):
    if cutoff is None:
        return list(xs), list(ys)
    out_x, out_y = [], []
    for x, y in zip(xs, ys):
        if x > cutoff:
            break
        out_x.append(float(x))
        out_y.append(float(y))
    return out_x, out_y


# T=5000 episode length in env-events (matches qtorch's env yaml train_T=17000;
# the PPO log's per-update `batch=` field confirms ~17000 events/episode).
T5000_EVENTS_PER_EPISODE = 17_000


def _wallclock_per_step(log_path: Path):
    """Return seconds-per-step from the last `elapsed=NNNNNs` line in a PPO/
    REINFORCE log, or None if not found."""
    import re
    if not log_path.exists():
        return None
    elapsed = step = None
    for line in log_path.read_text(errors="ignore").splitlines():
        m = re.search(r"elapsed=(\d+)s", line)
        n = re.search(r"@\s*(\d+)\b|update\s+(\d+)/", line)
        if m and n:
            elapsed = int(m.group(1))
            step = int(n.group(1) or n.group(2))
    if elapsed and step:
        return elapsed / step
    return None


def _step_meta(label, source_kind, run_name, root: Path, best: dict, hist: dict):
    """Per-step accounting: how much env data / wall-clock one 'step'
    (PPO update | REINFORCE update | qtorch epoch) costs."""
    meta = {"unit": None, "episodes_per_step": None,
            "events_per_step": None, "sec_per_step": None,
            "update_epochs": None}
    if source_kind == "qtorch_glob":
        meta["unit"] = "qtorch epoch"
        # train_batch is the trailing `_b<N>` in the config name.
        import re
        m = re.search(r"_b(\d+)$", run_name or "")
        tb = int(m.group(1)) if m else 1
        meta["episodes_per_step"] = tb
        meta["events_per_step"] = tb * T5000_EVENTS_PER_EPISODE
        meta["update_epochs"] = 1            # one gradient step per epoch
        return meta
    # json_dir (PPO or REINFORCE)
    if label.startswith("PPO"):
        meta["unit"] = "PPO update"
        bs = hist.get("batch_steps") or []
        if bs:
            meta["events_per_step"] = int(round(sum(bs) / len(bs)))
            meta["episodes_per_step"] = int(round(meta["events_per_step"]
                                                   / T5000_EVENTS_PER_EPISODE))
        cfg = best.get("ppo_config") or {}
        if cfg.get("episodes_per_batch"):
            meta["episodes_per_step"] = int(cfg["episodes_per_batch"])
        meta["update_epochs"] = cfg.get("update_epochs")
        if run_name == "setA_conservative":
            meta["episodes_per_step"] = 175  # from _SET_A_COMMON override
            meta["update_epochs"] = 1
        meta["sec_per_step"] = _wallclock_per_step(root / run_name / "log.txt")
        if meta["events_per_step"] is None and meta["episodes_per_step"]:
            meta["events_per_step"] = meta["episodes_per_step"] * T5000_EVENTS_PER_EPISODE
        return meta
    # REINFORCE
    meta["unit"] = "REINFORCE update"
    be = best.get("batch_episodes")
    if be:
        meta["episodes_per_step"] = int(be)
        meta["events_per_step"] = int(be) * T5000_EVENTS_PER_EPISODE
    meta["update_epochs"] = 1
    meta["sec_per_step"] = _wallclock_per_step(root / run_name / "log.txt")
    return meta


def _collect():
    rows = []
    for label, color, root, train_key, source_kind in ALGOS:
        if source_kind == "json_dir":
            forced = (FORCED_PPO_CONFIG if label.startswith("PPO")
                      else FORCED_REINFORCE_CONFIG.get(label))
            best, run_name = _pick_best_jsondir(root, forced=forced)
            if best is None:
                print(f"  [warn] {label}: no runs found in {root}")
                rows.append(dict(label=label, color=color, run_name=None,
                                  train_updates=[], train_costs=[],
                                  eval_updates=[], eval_costs=[],
                                  hp_label="", best=None, step_meta={}))
                continue
            h = best.get("hist", {}) or {}
            tu = [float(x) for x in h.get("update_idx", []) or []]
            tc = [float(x) for x in h.get(train_key, []) or []]
            eu = [float(x) for x in h.get("eval_update_idx", []) or []]
            ec = [float(x) for x in h.get("eval_cost_rate", []) or []]
            hp = _fmt_hp(best)
            sm = _step_meta(label, source_kind, run_name, root, best, h)
        elif source_kind == "qtorch_glob":
            history, run_name = _pick_best_qtorch(root, QTORCH_GLOB)
            if history is None:
                print(f"  [warn] {label}: no qtorch loss files in {root}")
                rows.append(dict(label=label, color=color, run_name=None,
                                  train_updates=[], train_costs=[],
                                  eval_updates=[], eval_costs=[],
                                  hp_label="", best=None, step_meta={}))
                continue
            tu = [float(rec["epoch"]) for rec in history]
            tc = [float(rec["train_loss"]) for rec in history]
            eu = [float(rec["epoch"]) for rec in history]
            ec = [float(rec["test_loss"]) for rec in history]
            hp = _qtorch_hp_label(run_name)
            sm = _step_meta(label, source_kind, run_name, root, {}, {})
        else:
            raise ValueError(f"unknown source_kind={source_kind}")
        rows.append(dict(
            label=label, color=color, run_name=run_name,
            train_updates=tu, train_costs=tc,
            eval_updates=eu, eval_costs=ec,
            hp_label=hp, step_meta=sm,
            best={"latest_eval": ec[-1] if ec else None,
                  "min_eval": min(ec) if ec else None,
                  "last_train_update": tu[-1] if tu else 0,
                  "last_eval_update": eu[-1] if eu else 0},
        ))
    return rows


# ── plots ──────────────────────────────────────────────────────────────────

def _fmt_int(v):
    if v is None:
        return "—"
    if v >= 1_000_000:
        return f"{v/1e6:.1f}M"
    if v >= 1_000:
        return f"{v/1e3:.0f}k"
    return f"{int(v)}"


def _caption_block(rows, sweep_best=None) -> str:
    """One line per algorithm: which config is plotted, its per-step batch /
    gradients / env-events, and whether it is the best of that algorithm's HP
    sweep (else which config is)."""
    out = []
    for r in rows:
        sm = r.get("step_meta") or {}
        eps = sm.get("episodes_per_step"); evs = sm.get("events_per_step")
        ge = sm.get("update_epochs"); unit = sm.get("unit", "step")
        # short unit suffix
        u = ("update" if "update" in (unit or "") else
             "epoch" if "epoch" in (unit or "") else "step")
        per_step = (f"b={eps if eps is not None else '—'}/{u}, "
                    f"{ge if ge is not None else '?'} grad/{u}, "
                    f"~{_fmt_int(evs)} env-ev/{u}")
        sb = (sweep_best or {}).get(r["label"])
        if sb is None:
            sweep_note = "best of HP sweep"
        elif r["run_name"] == sb["run_name"]:
            sweep_note = f"best of {sb['n_configs']}-config sweep (min {sb['min_eval']:.2f})"
        else:
            sweep_note = (f"plotted; sweep-best = {sb['run_name']} "
                          f"(min {sb['min_eval']:.2f} of {sb['n_configs']} configs)")
        run = r.get("run_name") or "—"
        out.append(f"{r['label']}: {run}  ·  {per_step}  ·  {sweep_note}")
    return "\n".join(out)


def _attach_caption(fig, caption: str | None):
    if not caption:
        return
    n = caption.count("\n") + 1
    fig.subplots_adjust(bottom=0.10 + 0.035 * n)
    fig.text(0.01, 0.005, caption, ha="left", va="bottom", fontsize=7,
             family="monospace")


def _plot_train(rows, out_path, smoothed=False, cutoff=None, sweep_best=None):
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for r in rows:
        if not r["train_updates"]:
            continue
        xs, ys = _truncate(r["train_updates"], r["train_costs"], cutoff)
        if not xs:
            continue
        if smoothed:
            ys = paper_style.rolling_mean(ys, SMOOTH_WINDOW).tolist()
        ax.plot(xs, ys, "-", color=r["color"], linewidth=1.6,
                label=f"{r['label']} ({r['run_name']})")
    ax.set_xlabel("Training step (PPO update; qtorch epoch)")
    ylab = "Training cost rate"
    if smoothed:
        ylab += f" (rolling mean, w={SMOOTH_WINDOW})"
    ax.set_ylabel(ylab)
    title = "Exp 5 — CS2 / setting2_normal (T=5000): training curves of best per algorithm"
    if cutoff is not None:
        title += f"  (≤ step {int(cutoff)})"
    else:
        title += "  (full training budget per algorithm)"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _attach_caption(fig, _caption_block(rows, sweep_best))
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _expanding_then_trailing_mean(ys, window: int):
    """Causal moving average with an expanding warm-up:
      point 1            → y[0]                       (raw)
      point 2            → mean(y[0:2])
      ...
      point k (k ≤ W)    → mean(y[0:k])               (expanding)
      point k (k >  W)   → mean(y[k-W:k])             (trailing width-W)
    At k = W the expanding mean equals the width-W trailing mean, so the
    transition is seamless. O(n) via a prefix sum.
    """
    y = np.asarray(ys, dtype=float)
    n = y.size
    if n == 0 or window <= 1:
        return y
    csum = np.concatenate([[0.0], np.cumsum(y)])
    out = np.empty(n)
    for i in range(n):
        k = i + 1                       # points seen so far (1-indexed)
        lo = max(0, k - window)         # trailing window start
        out[i] = (csum[k] - csum[lo]) / (k - lo)
    return out


def _plot_anchored(rows, out_path, kind="train",
                   dp_opt: float | None = None, cutoff: float | None = None,
                   sweep_best=None, clean=False):
    """Best-of-each curve, all anchored to a common start point at x=0 (so they
    visually originate together), then smoothed with an expanding-then-trailing
    moving average — raw at the first point, expanding window, then a fixed
    trailing window. No abrupt join.

    ``clean=True`` produces the paper-final styling: short algorithm names,
    broader/darker curves, axis labels "Step" / "Cost rate", and no title or
    bottom caption.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    xkey = "train_updates" if kind == "train" else "eval_updates"
    ykey = "train_costs" if kind == "train" else "eval_costs"

    # Common anchor = max over all curves' first values.
    firsts = []
    for r in rows:
        _, ys0 = _truncate(r[xkey], r[ykey], cutoff)
        if ys0:
            firsts.append(float(ys0[0]))
    anchor = max(firsts) if firsts else None

    for r in rows:
        xs, ys = _truncate(r[xkey], r[ykey], cutoff)
        if not xs:
            continue
        xs = [float(v) for v in xs]
        ys = [float(v) for v in ys]
        if anchor is not None and xs[0] > 0.5:
            xs = [0.0] + xs
            ys = [anchor] + ys
        n = len(ys)
        window = max(3, int(round(0.15 * n)))
        sm = _expanding_then_trailing_mean(ys, window).tolist()
        color = CLEAN_COLORS.get(r["label"], r["color"]) if clean else r["color"]
        lw = 3.0 if clean else 1.8
        lab = (CLEAN_LABELS.get(r["label"], r["label"]) if clean
               else f"{r['label']} ({r['run_name']})")
        ax.plot(xs, sm, "-", color=color, linewidth=lw, label=lab)

    if dp_opt is not None:
        dp_lab = (f"DP optimal (cost = {dp_opt:.2f})" if clean
                  else f"DP optimal = {dp_opt:.2f}")
        ax.axhline(dp_opt, color="black", linestyle="--",
                    linewidth=(2.6 if clean else 1.4),
                    alpha=0.9, label=dp_lab)

    if clean:
        ax.set_xlabel("Step", fontsize=22)
        ax.set_ylabel("Cost rate", fontsize=22)
        ax.tick_params(axis="both", labelsize=17)
        ax.legend(loc="best", fontsize=16)
        fig.tight_layout()
    else:
        ax.set_xlabel("Training step (PPO update; qtorch epoch)")
        ax.set_ylabel(("Training" if kind == "train" else "Eval")
                      + " cost rate (expanding→trailing moving average)")
        ttl = ("Exp 5 — CS2 / setting2_normal (T=5000): best per algorithm "
               "(anchored start, expanding→trailing smoothing)")
        if cutoff is not None:
            ttl += f"  (≤ step {int(cutoff)})"
        ax.set_title(ttl)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        _attach_caption(fig, _caption_block(rows, sweep_best))
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _plot_eval(rows, out_path, smoothed=False, cutoff=None,
               with_running_min=False, dp_opt: float | None = None,
               sweep_best=None):
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for r in rows:
        if not r["eval_updates"]:
            continue
        xs, ys = _truncate(r["eval_updates"], r["eval_costs"], cutoff)
        if not xs:
            continue
        if smoothed:
            ys = paper_style.rolling_mean(ys, 5).tolist()
        ax.plot(xs, ys, "-o", color=r["color"], linewidth=1.5,
                markersize=3, alpha=0.55,
                label=f"{r['label']} ({r['run_name']})")
        if with_running_min:
            rm = np.minimum.accumulate(np.asarray(ys, dtype=float))
            ax.plot(xs, rm, "-", color=r["color"], linewidth=2.4,
                    label=f"{r['label']} — best-so-far")
    if dp_opt is not None:
        ax.axhline(dp_opt, color="black", linestyle="--", linewidth=1.4,
                    alpha=0.85, label=f"DP optimal = {dp_opt:.2f}")
    ax.set_xlabel("Training step (PPO update; qtorch epoch)")
    ylab = "Eval cost rate (real CS2 env, T=5000)"
    if smoothed:
        ylab += " (rolling mean, w=5)"
    ax.set_ylabel(ylab)
    title = "Exp 5 — CS2 / setting2_normal (T=5000): eval curves of best per algorithm"
    if cutoff is not None:
        title += f"  (≤ step {int(cutoff)})"
    else:
        title += "  (full training budget per algorithm)"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    _attach_caption(fig, _caption_block(rows, sweep_best))
    paper_style.savefig(fig, out_path)
    plt.close(fig)


# ── outputs ────────────────────────────────────────────────────────────────

def _write_csv(rows, out_path, dp_opt):
    fields = ["algo", "run", "hp", "latest_eval", "min_eval",
              "last_train_step", "last_eval_step", "dp_optimal"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            be = r.get("best") or {}
            w.writerow({
                "algo": r["label"],
                "run": r["run_name"],
                "hp": r["hp_label"],
                "latest_eval": be.get("latest_eval"),
                "min_eval": be.get("min_eval"),
                "last_train_step": be.get("last_train_update"),
                "last_eval_step": be.get("last_eval_update"),
                "dp_optimal": dp_opt,
            })


def _write_takeaway(rows, dp_opt, common_cutoff=None, sweep_best=None):
    lines = [
        "# Experiment 5 — Algorithm comparison on CS2 / setting2_normal (T=5000)",
        "",
        "**Setup.** Long-horizon (T=5000) variant of the no-surge N-network.",
        "For each algorithm we picked the best config from its hyperparameter",
        "grid (lowest min-over-training eval cost) and plotted both training and",
        "eval curves. **All plots are step-wise / full extent** — there is no",
        "common-budget truncation (a PPO update, a qtorch epoch, and a REINFORCE",
        "update process very different amounts of data; see the table below).",
        "",
        f"**DP optimal** (true infinite-horizon avg cost; from `n_model_dp.py`):  "
        f"**{dp_opt:.2f}**  (loaded from `{DP_OPT_NPZ.name}`)",
        "",
        "**Best performing among the HP sweep, per algorithm:**",
    ]
    if sweep_best:
        for r in rows:
            sb = sweep_best.get(r["label"])
            if sb is None:
                lines.append(f"- **{r['label']}** — (no sweep data)")
                continue
            plotted = r["run_name"]
            note = ("" if plotted == sb["run_name"]
                    else f"  *(the curve plotted in the figures uses `{plotted}` instead)*")
            gap = (f"  Δ_DP = {sb['min_eval'] - dp_opt:+.2f}" if dp_opt is not None else "")
            lines.append(f"- **{r['label']}** — best performing among HP sweep "
                         f"({sb['n_configs']} configs): `{sb['run_name']}` "
                         f"({sb['hp_label']}) → min eval = {sb['min_eval']:.2f}.{gap}{note}")
        lines.append("")
    lines.append("**Per-algorithm curve plotted (config used in the figures):**")
    for r in rows:
        be = r.get("best") or {}
        lev = f"{be['latest_eval']:.2f}" if isinstance(be.get('latest_eval'), float) else "—"
        mev = f"{be['min_eval']:.2f}" if isinstance(be.get('min_eval'), float) else "—"
        gap = ("Δ_DP = " + f"{be['min_eval'] - dp_opt:+.2f}"
                 if (dp_opt is not None and isinstance(be.get('min_eval'), float))
                 else "")
        lines.append(f"- **{r['label']}**: `{r['run_name']}` ({r['hp_label']}) → "
                     f"min eval = {mev}, latest = {lev}.  {gap}")
    # ── Per-step accounting table ────────────────────────────────────────
    lines += [
        "",
        "## Per-step accounting (one 'step' is NOT the same across algorithms)",
        "",
        "Plots use the algorithm-native step on the x-axis. The table below says",
        "how much *environment data* and *wall-clock* one step actually costs, so",
        "step-counts are not directly comparable. The eval cost (real-env greedy,",
        "y-axis) is the apples-to-apples metric.",
        "",
        "| Algorithm (config) | step unit | episodes/step | env-events/step | grad steps/step | wall-clock/step |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        sm = r.get("step_meta") or {}
        eps = sm.get("episodes_per_step")
        evs = sm.get("events_per_step")
        ge = sm.get("update_epochs")
        sec = sm.get("sec_per_step")
        eps_s = f"{eps}" if eps is not None else "—"
        evs_s = (f"{evs:,}" if isinstance(evs, (int, float)) else "—")
        ge_s = f"{ge}" if ge is not None else "—"
        sec_s = (f"{sec:.0f} s" if isinstance(sec, (int, float))
                  else "—")
        lines.append(f"| {r['label']} (`{r['run_name']}`) | "
                     f"{sm.get('unit','—')} | {eps_s} | {evs_s} | {ge_s} | {sec_s} |")
    # ratio note
    evs_by = {r["label"]: (r.get("step_meta") or {}).get("events_per_step")
              for r in rows}
    base = evs_by.get("Pathwise (qtorch, PPO-matched net)")
    if base:
        ratios = []
        for r in rows:
            v = (r.get("step_meta") or {}).get("events_per_step")
            if v:
                ratios.append(f"{r['label'].split(' (')[0]} ≈ {v/base:.0f}×")
        if ratios:
            lines += ["",
                      "Env-events per step, relative to one qtorch epoch: "
                      + ", ".join(ratios) + ".",
                      "(So e.g. a PPO update processes far more environment "
                      "interaction than a qtorch epoch — keep this in mind when "
                      "reading the step-wise curves.)"]
    lines += [
        "",
        "Note: T=5000 ≈ 17,000 env-events per episode (matches the qtorch env "
        "yaml's `train_T=17000`; the PPO log's per-update `batch=` field "
        "confirms ~17k events/episode). 'env-events/step' = episodes/step × "
        "≈17,000.",
    ]
    (ANALYSIS_DIR / "algo_compare.md").write_text("\n".join(lines) + "\n")


def _collect_all():
    """{algo_label: (base_color, [run_dict, ...])} of every config sorted
    by min_eval ascending."""
    out = {}
    for label, color, root, train_key, source_kind in ALGOS:
        runs = []
        if source_kind == "json_dir":
            if not Path(root).exists():
                out[label] = (color, [])
                continue
            for sub in sorted(Path(root).iterdir()):
                if not sub.is_dir():
                    continue
                d = _load_run(sub)
                if d is None:
                    continue
                h = d.get("hist", {}) or {}
                ec = list(h.get("eval_cost_rate", []) or [])
                if not ec:
                    continue
                tu = [float(x) for x in h.get("update_idx", []) or []]
                tc = [float(x) for x in h.get(train_key, []) or []]
                eu = [float(x) for x in h.get("eval_update_idx", []) or []]
                ec = [float(x) for x in ec]
                runs.append(dict(
                    run_name=sub.name, hp_label=_fmt_hp(d),
                    train_updates=tu, train_costs=tc,
                    eval_updates=eu, eval_costs=ec,
                    min_eval=min(ec),
                    last_train_update=tu[-1] if tu else 0,
                ))
        elif source_kind == "qtorch_glob":
            if not Path(root).exists():
                out[label] = (color, [])
                continue
            for path in sorted(Path(root).glob(QTORCH_GLOB)):
                # Exclude the T=1500 sweep files
                if "_T1500_" in path.name:
                    continue
                try:
                    history = json.loads(path.read_text())
                except json.JSONDecodeError:
                    continue
                if not history:
                    continue
                ec = [float(rec["test_loss"]) for rec in history]
                tu = [float(rec["epoch"]) for rec in history]
                tc = [float(rec["train_loss"]) for rec in history]
                stem = path.stem
                for pref in ("cs2_setting2_normal_",):
                    if stem.startswith(pref):
                        stem = stem[len(pref):]
                runs.append(dict(
                    run_name=stem, hp_label=_qtorch_hp_label(stem),
                    train_updates=tu, train_costs=tc,
                    eval_updates=tu, eval_costs=ec,
                    min_eval=min(ec),
                    last_train_update=tu[-1] if tu else 0,
                ))
        runs.sort(key=lambda r: r["min_eval"])
        out[label] = (color, runs)
    return out


def _plot_all_configs(all_runs, out_path, *, kind: str, smoothed: bool = False,
                      cutoff: float | None = None,
                      dp_opt: float | None = None,
                      smooth_window: int = SMOOTH_WINDOW):
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    legend_handles, legend_labels = [], []
    for label, (base_color, runs) in all_runs.items():
        if not runs:
            continue
        shades = paper_style.shade_colors(base_color, len(runs))
        for shade, r in zip(shades, runs):
            xs_full = r["train_updates"] if kind == "train" else r["eval_updates"]
            ys_full = r["train_costs"] if kind == "train" else r["eval_costs"]
            if not xs_full:
                continue
            xs, ys = _truncate(xs_full, ys_full, cutoff)
            if not xs:
                continue
            if smoothed:
                ys = paper_style.rolling_mean(ys, smooth_window).tolist()
            ax.plot(xs, ys, "-", color=shade, linewidth=1.0, alpha=0.85)
        proxy_color = shades[len(shades) // 2] if len(shades) else base_color
        legend_handles.append(plt.Line2D([0], [0], color=proxy_color, linewidth=2.4))
        legend_labels.append(f"{label}  ({len(runs)} configs)")
    if dp_opt is not None and kind == "eval":
        line = ax.axhline(dp_opt, color="black", linestyle="--", linewidth=1.4,
                            alpha=0.85)
        legend_handles.append(line)
        legend_labels.append(f"DP optimal = {dp_opt:.2f}")
    ax.set_xlabel("Training step (PPO update; qtorch epoch)")
    if kind == "train":
        ylab = "Training cost rate"
        if smoothed:
            ylab += f" (rolling mean, w={smooth_window})"
    else:
        ylab = "Eval cost rate (real CS2 env, T=5000)"
        if smoothed:
            ylab += " (rolling mean, w=5)"
    ax.set_ylabel(ylab)
    title = (f"Exp 5 — CS2 / setting2_normal (T=5000): all configs"
             f" — {'training' if kind == 'train' else 'eval'} curves")
    if cutoff is not None:
        title += f"  (≤ step {int(cutoff)})"
    ax.set_title(title)
    ax.legend(legend_handles, legend_labels, loc="upper right", fontsize=9)
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def main():
    print("=== Exp 5 / CS2 setting2_normal (T=5000): algorithm comparison ===")
    rows = _collect()
    for r in rows:
        be = r.get("best") or {}
        lev = f"{be['latest_eval']:.2f}" if isinstance(be.get('latest_eval'), float) else "NA"
        mev = f"{be['min_eval']:.2f}" if isinstance(be.get('min_eval'), float) else "NA"
        print(f"  {r['label']:<28s}  best_run={r['run_name']}  hp=({r['hp_label']})  "
              f"min_eval={mev}  latest_eval={lev}  steps={be.get('last_train_update', 0)}")
    dp_opt = _load_dp_optimal()
    if dp_opt is not None:
        print(f"\nDP optimal (infinite-horizon avg cost, λ=(0.9,0.8), μ=(1,1,1)): {dp_opt:.4f}")
    else:
        print("\n[warn] DP optimal not found at:", DP_OPT_NPZ)

    # ── Best-of-sweep summary (which config won the HP sweep, per algo) ──
    all_runs_early = _collect_all()
    sweep_best = {}
    for label, (color, runs) in all_runs_early.items():
        if not runs:
            sweep_best[label] = None
            continue
        b = runs[0]            # _collect_all sorts ascending by min_eval
        sweep_best[label] = {"n_configs": len(runs),
                             "run_name": b["run_name"],
                             "hp_label": b["hp_label"],
                             "min_eval": b["min_eval"]}
    print("\nBest performing among HP sweep (by min-over-training eval cost):")
    for r in rows:
        sb = sweep_best.get(r["label"])
        if sb is None:
            print(f"  {r['label']:<36s}  (no sweep data)"); continue
        plotted = r["run_name"]
        note = "" if plotted == sb["run_name"] else f"   [plotted curve uses '{plotted}']"
        print(f"  {r['label']:<36s}  best of {sb['n_configs']} configs: "
              f"{sb['run_name']} ({sb['hp_label']}) → min eval = {sb['min_eval']:.2f}{note}")

    # ── Per-step accounting (printed) ────────────────────────────────────
    print("\nPer-step accounting (one 'step' differs across algorithms):")
    for r in rows:
        sm = r.get("step_meta") or {}
        eps = sm.get("episodes_per_step"); evs = sm.get("events_per_step")
        sec = sm.get("sec_per_step")
        evs_s = f"{evs:,}" if isinstance(evs, (int, float)) else "—"
        sec_s = f"{sec:.0f}s/step" if isinstance(sec, (int, float)) else "—"
        print(f"  {r['label']:<36s}  unit={sm.get('unit','—'):<18s}  "
              f"episodes/step={eps if eps is not None else '—'}  "
              f"env-events/step={evs_s}  {sec_s}")

    # ── Website figure: smoothed eval curves only ──
    # Produces algo_compare.{png,pdf}, the one figure shown on the website.
    _plot_eval(rows, FIGS_DIR / "algo_compare.png",
                smoothed=True, cutoff=None, dp_opt=dp_opt, sweep_best=sweep_best)
    _write_csv(rows, ANALYSIS_DIR / "algo_compare_summary.csv", dp_opt)
    _write_takeaway(rows, dp_opt, sweep_best=sweep_best)

    print(f"\nWrote {FIGS_DIR}/algo_compare.{{png,pdf}}")
    print(f"Wrote {ANALYSIS_DIR}/algo_compare.md + algo_compare_summary.csv")


if __name__ == "__main__":
    main()
