"""Experiment 3 — Zero-shot generalisation (transfer matrix, CS1).

Claim: evaluating a learned policy only on its training instance hides
brittleness. A proper benchmark suite exposes this by asking: how well does
`model trained on instance A` perform on instance B?

We build the CS1 5×5 transfer matrix and plot:

  entry[i, j] = mean cost_rate of (the pinned PPO config trained on instance i,
                final policy / model_final.pt) when evaluated on instance j.

Source configs are pinned per instance in `CS1_TRANSFER_CONFIGS`.

Then we normalise by the column-native cost (the diagonal) and plot the
**relative transfer cost**:

  rel[i, j] = entry[i, j] / entry[j, j]

so the diagonal is exactly 1.0 and off-diagonals say "how many times worse
than training-and-testing natively." A cell of 2.5× means the transferred
policy costs 2.5× the native policy on that target.

Output (website-focused):
  - ``figures/data/cs1_transfer.csv``  - 5x5 transfer matrix consumed by the
    companion website's interactive matrix widget. No static PNG is produced;
    the website renders the heatmap in JavaScript.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch

# Data location (artifacts/ in-repo, or OR_BENCH_DATA_ROOT, or ./runs/).
from ._data_root import cs1_root as _cs1_root_fn, cs2_root as _cs2_root_fn  # noqa: E402
_CS1_ROOT = _cs1_root_fn()  # noqa: E402
_CS2_ROOT = _cs2_root_fn()  # noqa: E402

# CS1 env + policy + eval helpers come from the library (used to live in the
# upstream `run_respective_slow_sweep.py` monolith; analysis used to dynamically
# import that monolith).
from or_benchmark.cs1.env import TwoClassAsymmetricSlowdownEnv  # noqa: E402
from or_benchmark.cs1.policy import ActorCritic, obs_encode, mask_logits  # noqa: E402
from or_benchmark.cs1.evaluation import evaluate  # noqa: E402


from . import paper_style  # noqa: E402
from .common import ANALYSIS_DIR, FIGS_DIR as _FIGS_ROOT, CS1_INSTANCES  # noqa: E402

paper_style.apply()

# Outputs go to figures/data/ (CSV consumed by the website's interactive
# transfer matrix). No PNG is shipped to the website for this experiment.
FIGS_DIR = _FIGS_ROOT / "data"
FIGS_DIR.mkdir(parents=True, exist_ok=True)


# ── CS1 helpers (replace the prior dynamic-import of the upstream monolith) ──

class _CS1_MOD:
    """Namespace shim so existing code paths that referenced
    ``CS1_MOD.X`` keep working after the refactor to ``or_benchmark.cs1``."""

    ActorCritic = ActorCritic
    TwoClassAsymmetricSlowdownEnv = TwoClassAsymmetricSlowdownEnv
    obs_encode = staticmethod(obs_encode)
    mask_logits = staticmethod(mask_logits)
    evaluate = staticmethod(evaluate)


CS1_MOD = _CS1_MOD

# Source policy pinned per instance (the same configs featured elsewhere in the
# paper). The transfer matrix uses each run's *final* policy (model_final.pt).
CS1_TRANSFER_CONFIGS = {
    "k8_k25":  "seed_42",
    "k8_k200": "seed_42",
    "k10_k10": "baseline",
    "k20_k20": "lr_linear_decay",
    "no_slow": "relu_h64",
}

# Display labels (math notation, consistent with the policy-map figures).
CS1_INSTANCE_LABELS = {
    "k8_k25":  r"$k_1{=}8,\ k_2{=}25$",
    "k8_k200": r"$k_1{=}8,\ k_2{=}200$",
    "k10_k10": r"$k_1{=}k_2{=}10$",
    "k20_k20": r"$k_1{=}k_2{=}20$",
    "no_slow": r"No slowdown",
}


def _greedy_policy_factory(mod, model, obs_scale):
    def policy_fn(env, obs):
        obs_t = torch.tensor(mod.obs_encode(obs, obs_scale),
                             dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(env.valid_action_mask(),
                            dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs_t)
            logits = mod.mask_logits(logits, mask)
            return int(torch.argmax(logits, dim=-1).item())
    return policy_fn


def _make_env_fn(mod, env_cfg):
    EnvCls = getattr(mod, "TwoClassAsymmetricSlowdownEnv")
    def env_fn(seed):
        return EnvCls(dict(env_cfg), seed=seed, init_q=(0, 0))
    return env_fn


def _build_model(mod, ppo_cfg, obs_dim):
    return mod.ActorCritic(
        obs_dim=obs_dim,
        hidden=int(ppo_cfg.get("hidden", 64)),
        activation=str(ppo_cfg.get("activation", "tanh")),
    )


def _cs1_pinned_run(instance_dir: Path, instance_name: str):
    """Return (RunData, run_dir) for the pinned source config of this instance."""
    from .common import load_instance
    runs = load_instance(instance_dir, instance_name)
    if not runs:
        return None, None
    want = CS1_TRANSFER_CONFIGS.get(instance_name)
    match = next((r for r in runs if r.config == want), None)
    if match is None:
        print(f"  [warn] pinned config '{want}' not found for {instance_name}; "
              f"falling back to min-best_eval run")
        match = min(runs, key=lambda r: r.best_eval)
    return match, instance_dir / match.config


def _cs1_eval_transfer(src_ppo_cfg, model_path, target_env_cfg,
                       episodes=500, seed=500_000):
    obs_dim = 2
    model = _build_model(CS1_MOD, src_ppo_cfg, obs_dim)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    env_fn = _make_env_fn(CS1_MOD, target_env_cfg)
    policy_fn = _greedy_policy_factory(
        CS1_MOD, model, float(src_ppo_cfg.get("obs_scale", 1.0)))
    res = CS1_MOD.evaluate(env_fn, policy_fn, episodes=episodes, seed=seed)
    return float(res[0])


# ── plots ──────────────────────────────────────────────────────────────────

# Lightened RdYlGn_r: drop the very dark green/red ends so cells read softer.
_RELCOST_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "RdYlGn_r_light", plt.get_cmap("RdYlGn_r")(np.linspace(0.13, 0.80, 256)))


def _plot_relcost(matrix, row_labels, col_labels, out_path,
                  vmax_cap: float = 5.0):
    data = np.array(matrix, dtype=float)
    # Per-column denominator = diagonal (native cost on that instance)
    native = np.array([data[j, j] if j < data.shape[0] else np.nan
                       for j in range(data.shape[1])])
    rel = data / native[np.newaxis, :]
    data_clip = np.clip(rel, 1.0, vmax_cap)

    fig, ax = plt.subplots(figsize=(max(4, 1.35 * len(col_labels) + 3.5),
                                     0.7 * len(row_labels) + 2.2))
    im = ax.imshow(data_clip, cmap=_RELCOST_CMAP, vmin=1.0, vmax=vmax_cap,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=15)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=15)
    ax.set_xlabel("Evaluated on", fontsize=16, labelpad=8)
    ax.set_ylabel("Policy trained on", fontsize=16, labelpad=10)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=13)
    # Color is capped at vmax_cap; mark the top tick as a "≥" cap so the bar
    # is not mistaken for the true range (cells print the real ratio).
    _ticks = list(range(1, int(vmax_cap) + 1))
    cbar.set_ticks(_ticks)
    cbar.set_ticklabels([f"{t}×" for t in _ticks[:-1]]
                        + [f"≥{int(vmax_cap)}×"])
    # Annotate cells with the ratio (all black)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=14, color="black")
            else:
                label = f"{v:.2f}×" if v < 10 else f"{v:.0f}×"
                ax.text(j, i, label, ha="center", va="center",
                        fontsize=14, color="black")
    fig.tight_layout()
    paper_style.savefig(fig, out_path)
    plt.close(fig)


def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ── orchestration ──────────────────────────────────────────────────────────

def do_cs1(episodes: int = 500):
    print(f"\n=== Exp 3: CS1 transfer matrix ({episodes} eps) ===")
    src_runs = {}
    for inst, inst_dir in CS1_INSTANCES.items():
        run, run_dir = _cs1_pinned_run(inst_dir, inst)
        if run is None:
            print(f"  [warn] no runs at {inst_dir}; skipping as a source")
            continue
        src_runs[inst] = (run, run_dir)
        print(f"  source on {inst:<10s} -> {run.config:<22s} "
              f"(final_cost={run.final_cost:.2f})")

    target_env_cfgs = {
        inst: src_runs[inst][0].env_config
        for inst in src_runs if src_runs[inst][0].env_config
    }

    row_labels = list(src_runs.keys())
    col_labels = list(target_env_cfgs.keys())
    matrix = []
    for src in row_labels:
        src_run, src_dir = src_runs[src]
        # Use the *final* policy (end of training).
        model_path = src_dir / "model_final.pt"
        if not model_path.exists():
            model_path = src_dir / "model_best.pt"
        row = []
        for tgt in col_labels:
            tgt_cfg = target_env_cfgs[tgt]
            if not model_path.exists():
                row.append(float("nan"))
                continue
            ppo = src_run.full_results["ppo_config"]
            cost = _cs1_eval_transfer(
                src_run.hyperparams | {"hidden": ppo.get("hidden", 64),
                                       "activation": ppo.get("activation", "tanh"),
                                       "obs_scale": ppo.get("obs_scale", 1.0)},
                model_path, tgt_cfg, episodes=episodes,
            )
            print(f"  {src:<10s} -> {tgt:<10s}: {cost:.2f}")
            row.append(cost)
        matrix.append(row)

    header = ["source_instance"] + col_labels
    _write_csv(FIGS_DIR / "cs1_transfer.csv", header,
               [[src] + row for src, row in zip(row_labels, matrix)])
    # No static PNG: the website renders the matrix interactively from the CSV.

    # Native (diagonal) costs — reported separately for the caption.
    data = np.array(matrix, dtype=float)
    print("\n  Native (diagonal) cost per instance — for the figure caption:")
    for j, c in enumerate(col_labels):
        if j < data.shape[0]:
            print(f"    {c:<10s} ({CS1_TRANSFER_CONFIGS.get(c,'?')}): "
                  f"{data[j, j]:.2f}")
    return matrix, row_labels, col_labels


def _write_takeaway(cs1):
    lines = ["# Experiment 3 — Zero-shot generalisation (CS1 transfer matrix)", ""]
    if cs1 is not None:
        matrix, rows, cols = cs1
        data = np.array(matrix, dtype=float)
        diag = np.array([data[j, j] for j in range(min(data.shape))])
        rel = data / diag[np.newaxis, :]
        off = rel.copy()
        for j in range(off.shape[1]):
            if j < off.shape[0]:
                off[j, j] = np.nan
        mean_off = float(np.nanmean(off))
        max_off = float(np.nanmax(off))
        native = "; ".join(
            f"{cols[j]} ({CS1_TRANSFER_CONFIGS.get(cols[j], '?')}) = {data[j, j]:.2f}"
            for j in range(min(data.shape)))
        lines += [
            "**Metric:** relative transfer cost = cost(source→target) / cost(native target),",
            "using each source instance's *final* PPO policy. Diagonal = 1.0 by",
            "construction. Off-diagonals >1.0 mean a transfer penalty.",
            "",
            f"- Mean off-diagonal ratio: {mean_off:.2f}×",
            f"- Worst off-diagonal ratio: {max_off:.2f}×",
            f"- Native (diagonal) cost per instance: {native}",
            "",
        ]
    lines += [
        "**Takeaway:** A PPO policy that is competitive on its native instance",
        "is not automatically competitive on neighbouring instances in the same",
        "family. Transfer matrices expose this directly — a dimension of algorithm",
        "behaviour that is only measurable when the benchmark ships a family of",
        "related instances with a common policy interface.",
    ]
    (ANALYSIS_DIR / "cs1_transfer.md").write_text("\n".join(lines) + "\n")
    return lines


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()

    cs1 = do_cs1(episodes=args.episodes)
    _write_takeaway(cs1)
    print(f"\nWrote {FIGS_DIR}/cs1_transfer.csv")
    print(f"Wrote {ANALYSIS_DIR}/cs1_transfer.md")


if __name__ == "__main__":
    main()
