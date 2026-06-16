"""Miscellaneous helpers for CS2: plot/render, training schedules, config
loading, and post-run summary writing.

All function bodies are byte-identical to the originals in
``or_benchmark.cs2.train_ppo`` (pre-refactor). Only the file boundary,
imports, and a handful of new top-level helpers (``_load_env_cfg``,
``_build_ppo_config_from_args``, ``_add_ppo_cli_flags``) are new.

The plot helpers that call :func:`or_benchmark.cs2.policy.mask_logits` accept
a ``work_conservation`` keyword that's threaded into a local partial; the
inner code is unchanged from the original trainer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .policy import ActorCritic, obs_encode, mask_logits as _mask_logits
from .evaluation import simulate_trajectory


# ============================================================
# Plotting trajectories (uses _shade_arrival_profile to mark surge windows)
# ============================================================
def _shade_arrival_profile(ax, env_cfg):
    profile = env_cfg.get("arrival_profile", [(0.0, 1.0, (1.0, 1.0))])
    T = float(env_cfg["horizon_T"])
    base_lam = np.array(env_cfg["lambdas"], dtype=float)
    for start_frac, end_frac, mults in profile:
        mults = np.asarray(mults, dtype=float)
        if np.allclose(mults, np.ones_like(mults)):
            continue
        t0 = float(start_frac) * T
        t1 = float(end_frac) * T
        label = f"surge [{base_lam[0]*mults[0]:.2f}, {base_lam[1]*mults[1]:.2f}]"
        ax.axvspan(t0, t1, color="gold", alpha=0.14, label=label)


def _save_single_policy_trajectories(env_fn, policy_fn, name, save_path,
                                     env_cfg,
                                     K1=8, K2=40, base_seed=99999,
                                     num_episodes=20, eps_per_panel=5):
    num_panels = (num_episodes + eps_per_panel - 1) // eps_per_panel
    ncols = 5
    nrows = max(1, (num_panels + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for panel in range(num_panels):
        row, col = divmod(panel, ncols)
        ax = axes[row][col]
        ep_start = panel * eps_per_panel
        ep_end = min(ep_start + eps_per_panel, num_episodes)

        for ep in range(ep_start, ep_end):
            seed = base_seed + ep
            times, q1s, q2s = simulate_trajectory(env_fn, policy_fn, seed=seed)
            ax.step(times, q1s, where="post",
                    label="q1" if ep == ep_start else None,
                    color="#2196F3", linewidth=0.8, alpha=0.6)
            ax.step(times, q2s, where="post",
                    label="q2" if ep == ep_start else None,
                    color="#FF9800", linewidth=0.8, alpha=0.6)

        _shade_arrival_profile(ax, env_cfg)

        ylims = ax.get_ylim()
        if K1 <= ylims[1] * 2:
            ax.axhline(y=K1, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        if K2 <= ylims[1] * 2:
            ax.axhline(y=K2, color="purple", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(f"Ep {ep_start + 1}-{ep_end}", fontsize=8)

        if col == 0:
            ax.set_ylabel("Waiting queue length", fontsize=8)
        if row == 0 and col == 0:
            handles, labels = ax.get_legend_handles_labels()
            dedup = []
            seen = set()
            for h, lab in zip(handles, labels):
                if lab not in seen:
                    dedup.append((h, lab))
                    seen.add(lab)
            if dedup:
                ax.legend([x[0] for x in dedup], [x[1] for x in dedup], loc="upper right", fontsize=6)

    for panel in range(num_panels, nrows * ncols):
        row, col = divmod(panel, ncols)
        axes[row][col].set_visible(False)

    for col in range(ncols):
        if axes[nrows - 1][col].get_visible():
            axes[nrows - 1][col].set_xlabel("Time", fontsize=8)

    plt.suptitle(name, fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ============================================================
# Training schedules (used by ppo_train)
# ============================================================
def _decay(progress, start, end, decay_type):
    if decay_type == "constant":
        return start
    if decay_type == "linear":
        return start + (end - start) * progress
    if decay_type == "cosine":
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown decay_type: {decay_type}")


def _lr_schedule(update_i, total_updates, warmup_frac, min_frac, decay_type="cosine"):
    warmup_updates = int(total_updates * warmup_frac)
    if update_i <= warmup_updates:
        if warmup_updates == 0:
            return 1.0
        return min_frac + (1.0 - min_frac) * (update_i / warmup_updates)
    progress = (update_i - warmup_updates) / max(1, total_updates - warmup_updates)
    return _decay(progress, 1.0, min_frac, decay_type)


def _ent_schedule(update_i, total_updates, ent_start, ent_final, decay_type="linear"):
    frac = update_i / max(1, total_updates)
    return _decay(frac, ent_start, ent_final, decay_type)

# ============================================================
# Training-history plots
# ============================================================
def save_training_plots(hist, out_dir, title_prefix=""):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist["update_idx"], hist["train_batch_cost_rate"], linewidth=1, label="Train (batch mean)")
    if len(hist["eval_update_idx"]) > 0:
        ax.plot(hist["eval_update_idx"], hist["eval_cost_rate"], marker="o", label="Eval (greedy)")
    ax.set_xlabel("Update index")
    ax.set_ylabel("Cost rate")
    ax.set_title(f"{title_prefix}Training & eval cost rate")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "cost_rate.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist["update_idx"], hist["train_batch_total_cost"], linewidth=1, label="Train (batch mean)")
    if len(hist["eval_update_idx"]) > 0:
        ax.plot(hist["eval_update_idx"], hist["eval_total_cost"], marker="o", label="Eval (greedy)")
    ax.set_xlabel("Update index")
    ax.set_ylabel("Total episode cost")
    ax.set_title(f"{title_prefix}Finite-horizon total cost")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "total_cost.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hist["update_idx"], hist["batch_steps"], linewidth=1)
    ax.set_xlabel("Update index")
    ax.set_ylabel("Steps in batch")
    ax.set_title(f"{title_prefix}Batch size (steps) per update")
    plt.tight_layout()
    fig.savefig(out_dir / "batch_steps.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hist["eval_update_idx"], [100 * x for x in hist["eval_block1_frac"]], marker="o", label="Block q1")
    ax.plot(hist["eval_update_idx"], [100 * x for x in hist["eval_block2_frac"]], marker="o", label="Block q2")
    ax.set_xlabel("Update index")
    ax.set_ylabel("Blocking fraction (%)")
    ax.set_title(f"{title_prefix}Blocking fractions")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "blocking.png", dpi=150)
    plt.close(fig)

    if "eval_disc_return" in hist and len(hist["eval_disc_return"]) > 0:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(hist["eval_update_idx"], hist["eval_disc_return"], marker="o", color="green", label="Eval disc. return")
        ax.set_xlabel("Update index")
        ax.set_ylabel("Discounted return")
        ax.set_title(f"{title_prefix}Discounted return (PPO objective)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_dir / "disc_return.png", dpi=150)
        plt.close(fig)


# ============================================================
# Policy maps (handles both 2D and 3D obs via time slices)
# ============================================================
def _compute_policy_grids(model, obs_scale, q_max=40, obs_dim=2, tau=0.0, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    argmax_grid = np.full((q_max + 1, q_max + 1), -1, dtype=int)
    prob_q1_grid = np.full((q_max + 1, q_max + 1), np.nan, dtype=float)

    for q1 in range(q_max + 1):
        for q2 in range(q_max + 1):
            if obs_dim == 3:
                obs = np.array([q1, q2, tau], dtype=np.float32)
            else:
                obs = np.array([q1, q2], dtype=np.float32)
            obs_t = torch.tensor(obs_encode(obs, obs_scale), dtype=torch.float32).unsqueeze(0)

            mask = np.zeros(2, dtype=np.float32)
            if q1 > 0:
                mask[0] = 1.0
            if q2 > 0:
                mask[1] = 1.0

            argmax_grid[q1, q2] = -1
            if mask.sum() == 0:
                continue

            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs_t)
                logits = mask_logits(logits, mask_t)
                probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

            argmax_grid[q1, q2] = int(np.argmax(probs))
            if q1 > 0 and q2 > 0:
                prob_q1_grid[q1, q2] = float(probs[0])

    return argmax_grid, prob_q1_grid


def _plot_hard_policy(ax, argmax_grid, q_max, K1, K2, title):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap_act = ListedColormap(["#2196F3", "#FF9800"])
    ax.imshow(argmax_grid.T, origin="lower", cmap=cmap_act, vmin=0, vmax=1,
              extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
    if K1 <= q_max:
        ax.axvline(x=K1 - 0.5, color="red", linestyle="--", linewidth=1.2)
    if K2 <= q_max:
        ax.axhline(y=K2 - 0.5, color="purple", linestyle="--", linewidth=1.0)
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.set_title(title)
    legend_elements = [
        Patch(facecolor="#2196F3", label="Serve q1 on s2"),
        Patch(facecolor="#FF9800", label="Serve q2 on s2"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)


def _plot_soft_policy(ax, prob_q1_grid, q_max, K1, K2, title):
    masked_prob = np.ma.masked_invalid(prob_q1_grid.T)
    im = ax.imshow(masked_prob, origin="lower", cmap="RdYlBu_r", vmin=0, vmax=1,
                   extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
    if K1 <= q_max:
        ax.axvline(x=K1 - 0.5, color="red", linestyle="--", linewidth=1.2)
    if K2 <= q_max:
        ax.axhline(y=K2 - 0.5, color="purple", linestyle="--", linewidth=1.0)
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.set_title(title)
    return im


def save_policy_maps(model, obs_scale, out_dir, title="", q_max=40, K1=8, K2=40,
                     work_conservation: bool = True,
                     filename="policy_map.png", update_idx=None, obs_dim=2,
                     time_slices=(0.20, 0.50, 0.80)):
    if obs_dim == 2:
        argmax_grid, prob_q1_grid = _compute_policy_grids(model, obs_scale, q_max, obs_dim=2, work_conservation=work_conservation)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        _plot_hard_policy(axes[0], argmax_grid, q_max, K1, K2, f"Argmax action\n{title}")
        im = _plot_soft_policy(axes[1], prob_q1_grid, q_max, K1, K2, f"P(serve q1)\n{title}")
        plt.colorbar(im, ax=axes[1])
        plt.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)

        if update_idx is not None:
            pm_dir = Path(out_dir) / "policy_maps"
            pm_dir.mkdir(parents=True, exist_ok=True)
            tag = f"u{update_idx:04d}"
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            _plot_hard_policy(axes[0], argmax_grid, q_max, K1, K2, f"Argmax action\n{title}")
            im = _plot_soft_policy(axes[1], prob_q1_grid, q_max, K1, K2, f"P(serve q1)\n{title}")
            plt.colorbar(im, ax=axes[1])
            plt.tight_layout()
            fig.savefig(pm_dir / f"combined_{tag}.png", dpi=150)
            plt.close(fig)
        return

    nrows = len(time_slices)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 6 * nrows), squeeze=False)
    for i, tau in enumerate(time_slices):
        argmax_grid, prob_q1_grid = _compute_policy_grids(model, obs_scale, q_max, obs_dim=3, tau=tau, work_conservation=work_conservation)
        _plot_hard_policy(axes[i, 0], argmax_grid, q_max, K1, K2, f"Argmax @ t/T={tau:.2f}\n{title}")
        im = _plot_soft_policy(axes[i, 1], prob_q1_grid, q_max, K1, K2, f"P(serve q1) @ t/T={tau:.2f}\n{title}")
        plt.colorbar(im, ax=axes[i, 1])
    plt.tight_layout()
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)

    if update_idx is not None:
        pm_dir = Path(out_dir) / "policy_maps"
        pm_dir.mkdir(parents=True, exist_ok=True)
        tag = f"u{update_idx:04d}"
        fig, axes = plt.subplots(nrows, 2, figsize=(14, 6 * nrows), squeeze=False)
        for i, tau in enumerate(time_slices):
            argmax_grid, prob_q1_grid = _compute_policy_grids(model, obs_scale, q_max, obs_dim=3, tau=tau, work_conservation=work_conservation)
            _plot_hard_policy(axes[i, 0], argmax_grid, q_max, K1, K2, f"Argmax @ t/T={tau:.2f}\n{title}")
            im = _plot_soft_policy(axes[i, 1], prob_q1_grid, q_max, K1, K2, f"P(serve q1) @ t/T={tau:.2f}\n{title}")
            plt.colorbar(im, ax=axes[i, 1])
        plt.tight_layout()
        fig.savefig(pm_dir / f"combined_{tag}.png", dpi=150)
        plt.close(fig)


# ============================================================
# Sweep summary writer
# ============================================================
def generate_summary(base_dir):
    base_dir = Path(base_dir)
    results = {}

    for results_file in sorted(base_dir.glob("*/results.json")):
        config_name = results_file.parent.name
        with open(results_file) as f:
            results[config_name] = json.load(f)

    if not results:
        print(f"No results found in {base_dir}/*/results.json")
        return

    lines = []
    lines.append("=" * 100)
    lines.append("SWEEP SUMMARY — 2Q2S N-network PPO (finite horizon + nonstationary arrivals)")
    lines.append("=" * 100)
    lines.append("")

    first = next(iter(results.values()))
    lines.append("BASELINES:")
    lines.append(f"  Random              cost_rate = {first['baselines']['random']['cost_rate']:.3f} ± {first['baselines']['random']['std']:.3f}   total_cost={first['baselines']['random']['total_cost']:.1f}")
    lines.append(f"  Q1 priority         cost_rate = {first['baselines']['q1_priority']['cost_rate']:.3f} ± {first['baselines']['q1_priority']['std']:.3f}   total_cost={first['baselines']['q1_priority']['total_cost']:.1f}")
    lines.append(f"  Q2 priority         cost_rate = {first['baselines']['q2_priority']['cost_rate']:.3f} ± {first['baselines']['q2_priority']['std']:.3f}   total_cost={first['baselines']['q2_priority']['total_cost']:.1f}")
    lines.append(f"  Affine threshold    cost_rate = {first['baselines']['affine_threshold']['cost_rate']:.3f} ± {first['baselines']['affine_threshold']['std']:.3f}   total_cost={first['baselines']['affine_threshold']['total_cost']:.1f}")
    lines.append(f"  Normalized thr.     cost_rate = {first['baselines']['normalized_threshold']['cost_rate']:.3f} ± {first['baselines']['normalized_threshold']['std']:.3f}   total_cost={first['baselines']['normalized_threshold']['total_cost']:.1f}")
    dp_bl = first['baselines'].get('dp_threshold_q1_2')
    if dp_bl:
        lines.append(f"  DP threshold(q1>2) cost_rate = {dp_bl['cost_rate']:.3f} ± {dp_bl['std']:.3f}   total_cost={dp_bl['total_cost']:.1f}")
    lines.append("")

    header = (
        f"{'Config':<20s} {'ObsD':>4s} {'Best eval':>10s} {'Final':>10s} {'Best model':>10s} "
        f"{'Tot(final)':>11s} {'blk1%':>8s} {'blk2%':>8s} {'scale':>6s} {'lr_pi':>8s} {'ep/bat':>6s} {'epochs':>6s}"
    )
    lines.append("PPO RESULTS (sorted by best eval):")
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    sorted_results = sorted(results.items(), key=lambda x: x[1]["best_eval"])

    for name, r in sorted_results:
        pcfg = r["ppo_config"]
        best_model_cr = r.get("ppo_best", {}).get("cost_rate", r["best_eval"])
        obs_dim = r.get("obs_dim", 2)
        line = (
            f"{name:<20s} {obs_dim:4d} {r['best_eval']:10.3f} {r['ppo_final']['cost_rate']:10.3f} "
            f"{best_model_cr:10.3f} {r['ppo_final']['total_cost']:11.1f} "
            f"{100*r['ppo_final']['block1']:7.1f}% {100*r['ppo_final']['block2']:7.1f}% "
            f"{pcfg['obs_scale']:6.0f} {pcfg['lr_policy']:8.1e} {pcfg['episodes_per_batch']:6d} {pcfg['update_epochs']:6d}"
        )
        lines.append(line)

    lines.append("-" * len(header))
    lines.append("")

    summary_text = "\n".join(lines)
    print(summary_text)

    summary_path = base_dir / "SUMMARY.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text)
    print(f"\nSummary saved to {summary_path}")



# ============================================================
# Config loading (env YAML + PPO CLI overrides)
# ============================================================


def _load_env_cfg(path_or_str) -> dict:
    """Load an env-config dict from a YAML file or a JSON string.

    The library does not ship paper-specific configs; the caller supplies
    them. ``paper_experiments/configs/networks/*.yaml`` is the canonical
    place these live for the paper. Outside the paper, a user can pass any
    YAML or JSON dict with the keys
    :class:`or_benchmark.cs2.env.TwoQueueTwoServerNEnv` accepts.
    """
    path = Path(path_or_str)
    if path.exists():
        text = path.read_text()
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise ImportError(
                    "PyYAML is required to load .yaml env configs. "
                    "Install with `pip install pyyaml`."
                ) from e
            return yaml.safe_load(text)
        return json.loads(text)
    return json.loads(path_or_str)
