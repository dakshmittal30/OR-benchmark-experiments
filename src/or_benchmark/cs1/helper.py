"""Miscellaneous helpers for CS1: plot/render, training schedules, config
loading, summary generation.

Plotting:
- ``_save_single_policy_trajectories``, ``save_trajectory_plots``,
  ``save_training_plots``, ``save_policy_maps``, ``save_policy_evolution``.
  Functions that call :func:`or_benchmark.cs1.policy.mask_logits` accept a
  ``work_conservation`` keyword that's threaded into a local partial.

PPO schedules (used by :func:`or_benchmark.cs1.training_ppo.ppo_train`):
- ``_decay``, ``_lr_schedule``, ``_ent_schedule``.

Config plumbing (used by :func:`or_benchmark.cs1.training_ppo.main`):
- ``_load_env_cfg``.

Post-run reporting:
- ``generate_summary`` , scans an output dir of training runs and writes a
  human-readable SUMMARY.txt.
"""

from __future__ import annotations

import json
import math
import os
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .policy import ActorCritic, obs_encode, mask_logits as _mask_logits
from .evaluation import simulate_trajectory


def _save_single_policy_trajectories(env_fn, policy_fn, name, save_path,
                                      k1=8, k2=None, base_seed=99999,
                                      num_episodes=20, eps_per_panel=5):
    """Save trajectory plots for a single policy to a single image file."""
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

        ax.axhline(y=k1, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        if k2 is not None:
            ax.axhline(y=k2, color="purple", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(f"Ep {ep_start + 1}-{ep_end}", fontsize=8)

        if col == 0:
            ax.set_ylabel("Queue length", fontsize=8)
        if row == 0 and col == 0:
            ax.legend(loc="upper right", fontsize=6)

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


def save_trajectory_plots(env_fn, baseline_policies, ppo_snapshots, obs_scale,
                           hidden, out_dir, k1=8, k2=None, activation="tanh", base_seed=99999,
                           num_episodes=100, eps_per_panel=5, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    """
    Plot queue trajectories (q1(t), q2(t)) for each policy.
    100 episodes total, split into 20 panels (5 episodes per panel).
    One figure saved per policy into out_dir/trajectories/.
    """
    out_dir = Path(out_dir)
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    # Collect all policies to plot
    policies = []  # list of (name, policy_fn)
    for name, pi_fn in baseline_policies:
        policies.append((name, pi_fn))

    # PPO snapshots
    snap_keys = sorted(ppo_snapshots.keys())
    for step in snap_keys:
        tmp_model = ActorCritic(hidden=hidden, activation=activation)
        tmp_model.load_state_dict(ppo_snapshots[step])
        tmp_model.eval()
        def make_greedy(m):
            def pi(env, q):
                obs = torch.tensor(obs_encode(q, obs_scale), dtype=torch.float32).unsqueeze(0)
                mask = torch.tensor(env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, _ = m(obs)
                    logits = mask_logits(logits, mask)
                    return int(torch.argmax(torch.softmax(logits, dim=-1), dim=-1).item())
            return pi
        policies.append((f"PPO update {step}", make_greedy(tmp_model)))

    num_panels = (num_episodes + eps_per_panel - 1) // eps_per_panel  # 20 for 100/5
    ncols = 5
    nrows = (num_panels + ncols - 1) // ncols  # 4 rows of 5 columns = 20 panels

    for pi_idx, (name, pi_fn) in enumerate(policies):
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows),
                                 sharex=True, sharey=True, squeeze=False)
        all_cost_rates = []

        for panel in range(num_panels):
            row, col = divmod(panel, ncols)
            ax = axes[row][col]
            ep_start = panel * eps_per_panel
            ep_end = min(ep_start + eps_per_panel, num_episodes)
            panel_crs = []

            for ep in range(ep_start, ep_end):
                seed = base_seed + ep
                times, q1s, q2s = simulate_trajectory(env_fn, pi_fn, seed=seed)
                label_q1 = "q1" if ep == ep_start else None
                label_q2 = "q2" if ep == ep_start else None
                ax.step(times, q1s, where="post", label=label_q1,
                        color="#2196F3", linewidth=0.8, alpha=0.6)
                ax.step(times, q2s, where="post", label=label_q2,
                        color="#FF9800", linewidth=0.8, alpha=0.6)

                if times[-1] > 0:
                    cr = np.trapz(q1s[:-1] + q2s[:-1], times[:-1]) / times[-1]
                    panel_crs.append(cr)
                    all_cost_rates.append(cr)

            ax.axhline(y=k1, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
            if k2 is not None:
                ax.axhline(y=k2, color="purple", linestyle="--", linewidth=0.8, alpha=0.5)
            ax.set_title(f"Ep {ep_start+1}-{ep_end}", fontsize=8)

            if panel_crs:
                mean_cr = np.mean(panel_crs)
                ax.text(0.02, 0.95, f"cr={mean_cr:.1f}",
                        transform=ax.transAxes, fontsize=7, va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

            if col == 0:
                ax.set_ylabel("Queue length", fontsize=8)
            if row == 0 and col == 0:
                ax.legend(loc="upper right", fontsize=6)

        # Hide any unused panels
        for panel in range(num_panels, nrows * ncols):
            row, col = divmod(panel, ncols)
            axes[row][col].set_visible(False)

        # Bottom row x-labels
        for col in range(ncols):
            if nrows - 1 < len(axes) and axes[nrows - 1][col].get_visible():
                axes[nrows - 1][col].set_xlabel("Time", fontsize=8)

        # Overall stats in suptitle
        if all_cost_rates:
            mean_cr = np.mean(all_cost_rates)
            std_cr = np.std(all_cost_rates)
            title = f"{name}  |  cost_rate: {mean_cr:.1f} ± {std_cr:.1f} ({num_episodes} episodes)"
        else:
            title = name
        plt.suptitle(title, fontsize=11)
        plt.tight_layout()
        safe_name = name.replace(" ", "_").replace("/", "_")
        fig.savefig(traj_dir / f"traj_{pi_idx:02d}_{safe_name}.png", dpi=150)
        plt.close(fig)


import math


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

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hist["update_idx"], hist["batch_steps"], linewidth=1)
    ax.set_xlabel("Update index")
    ax.set_ylabel("Steps in batch")
    ax.set_title(f"{title_prefix}Batch size (steps) per update")
    plt.tight_layout()
    fig.savefig(out_dir / "batch_steps.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hist["eval_update_idx"], [100 * x for x in hist["eval_q1slow_frac"]], marker="o")
    ax.set_xlabel("Update index")
    ax.set_ylabel("q1 slowdown time (%)")
    ax.set_title(f"{title_prefix}Queue 1 slowdown fraction")
    plt.tight_layout()
    fig.savefig(out_dir / "q1slow.png", dpi=150)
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


def save_policy_maps(model, obs_scale, out_dir, title="", q_max=200, k1=8, k2=None, filename="policy_map.png", *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    argmax_grid = np.full((q_max + 1, q_max + 1), -1, dtype=int)
    prob_q1_grid = np.full((q_max + 1, q_max + 1), np.nan, dtype=float)

    for q1 in range(q_max + 1):
        for q2 in range(q_max + 1):
            q_state = np.array([q1, q2], dtype=np.int64)
            obs = torch.tensor(obs_encode(q_state, obs_scale), dtype=torch.float32).unsqueeze(0)
            mask = np.zeros(3, dtype=np.float32)
            if q1 + q2 == 0:
                mask[2] = 1.0
            else:
                if q1 > 0: mask[0] = 1.0
                if q2 > 0: mask[1] = 1.0
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs)
                logits = mask_logits(logits, mask_t)
                probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            argmax_grid[q1, q2] = int(np.argmax(probs))
            if q1 > 0 and q2 > 0:
                prob_q1_grid[q1, q2] = float(probs[0])

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cmap_act = ListedColormap(["#2196F3", "#FF9800", "#9E9E9E"])
    ax = axes[0]
    ax.imshow(argmax_grid.T, origin="lower", cmap=cmap_act, vmin=0, vmax=2,
              extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
    ax.axvline(x=k1 - 0.5, color="red", linestyle="--", linewidth=1.5, label=f"k1={k1}")
    if k2 is not None and k2 <= q_max:
        ax.axhline(y=k2 - 0.5, color="green", linestyle="--", linewidth=1.5, label=f"k2={k2}")
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.set_title(f"Argmax action\n{title}")
    legend_elements = [Patch(facecolor="#2196F3", label="Serve q1"),
                       Patch(facecolor="#FF9800", label="Serve q2"),
                       Patch(facecolor="#9E9E9E", label="Idle")]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    ax = axes[1]
    masked_prob = np.ma.masked_invalid(prob_q1_grid.T)
    im2 = ax.imshow(masked_prob, origin="lower", cmap="RdYlBu_r", vmin=0, vmax=1,
                    extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
    ax.axvline(x=k1 - 0.5, color="red", linestyle="--", linewidth=1.5)
    if k2 is not None and k2 <= q_max:
        ax.axhline(y=k2 - 0.5, color="green", linestyle="--", linewidth=1.5)
    ax.set_xlabel("q1")
    ax.set_ylabel("q2")
    ax.set_title(f"P(serve q1)\n{title}")
    plt.colorbar(im2, ax=ax, label="P(serve q1)")

    plt.tight_layout()
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)


def save_policy_evolution(snapshots, obs_scale, out_dir, hidden=64, q_max=200, k1=8, k2=None, activation="tanh", num_to_show=None, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    """Save policy argmax + P(serve q1) at all training snapshots (or num_to_show evenly spaced)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    all_steps = sorted(snapshots.keys())
    if len(all_steps) == 0:
        return
    if num_to_show is None or len(all_steps) <= num_to_show:
        steps_to_plot = all_steps
    else:
        indices = np.linspace(0, len(all_steps) - 1, num_to_show, dtype=int)
        steps_to_plot = [all_steps[i] for i in indices]

    n = len(steps_to_plot)
    cmap_act = ListedColormap(["#2196F3", "#FF9800", "#9E9E9E"])

    # Row 1: argmax action, Row 2: P(serve q1)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, step in enumerate(steps_to_plot):
        tmp_model = ActorCritic(hidden=hidden, activation=activation)
        tmp_model.load_state_dict(snapshots[step])
        tmp_model.eval()

        argmax_grid = np.full((q_max + 1, q_max + 1), -1, dtype=int)
        prob_q1_grid = np.full((q_max + 1, q_max + 1), np.nan, dtype=float)

        for q1 in range(q_max + 1):
            for q2 in range(q_max + 1):
                q_state = np.array([q1, q2], dtype=np.int64)
                obs = torch.tensor(obs_encode(q_state, obs_scale), dtype=torch.float32).unsqueeze(0)
                mask = np.zeros(3, dtype=np.float32)
                if q1 + q2 == 0:
                    mask[2] = 1.0
                else:
                    if q1 > 0: mask[0] = 1.0
                    if q2 > 0: mask[1] = 1.0
                mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, _ = tmp_model(obs)
                    logits = mask_logits(logits, mask_t)
                    probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
                argmax_grid[q1, q2] = int(np.argmax(probs))
                if q1 > 0 and q2 > 0:
                    prob_q1_grid[q1, q2] = float(probs[0])

        # Argmax
        ax = axes[0, col]
        ax.imshow(argmax_grid.T, origin="lower", cmap=cmap_act, vmin=0, vmax=2,
                  extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
        ax.axvline(x=k1 - 0.5, color="red", linestyle="--", linewidth=1)
        if k2 is not None and k2 <= q_max:
            ax.axhline(y=k2 - 0.5, color="green", linestyle="--", linewidth=1)
        ax.set_title(f"Update {step}", fontsize=10)
        if col == 0:
            ax.set_ylabel("q2 (argmax)")
        ax.set_xlabel("q1")

        # P(serve q1)
        ax = axes[1, col]
        masked_prob = np.ma.masked_invalid(prob_q1_grid.T)
        ax.imshow(masked_prob, origin="lower", cmap="RdYlBu_r", vmin=0, vmax=1,
                  extent=[-0.5, q_max + 0.5, -0.5, q_max + 0.5], aspect="equal")
        ax.axvline(x=k1 - 0.5, color="red", linestyle="--", linewidth=1)
        if k2 is not None and k2 <= q_max:
            ax.axhline(y=k2 - 0.5, color="green", linestyle="--", linewidth=1)
        if col == 0:
            ax.set_ylabel("q2 (P(serve q1))")
        ax.set_xlabel("q1")

    # Add legend to first row
    legend_elements = [Patch(facecolor="#2196F3", label="Serve q1"),
                       Patch(facecolor="#FF9800", label="Serve q2"),
                       Patch(facecolor="#9E9E9E", label="Idle")]
    axes[0, -1].legend(handles=legend_elements, loc="upper right", fontsize=7)

    plt.suptitle("Policy evolution during training", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "policy_evolution.png", dpi=150)
    plt.close(fig)


# ============================================================
# Training schedules (used by ppo_train)
# ============================================================


def _decay(progress, start, end, decay_type):
    if decay_type == "constant":
        return start
    elif decay_type == "linear":
        return start + (end - start) * progress
    elif decay_type == "cosine":
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown decay_type: {decay_type}")


def _lr_schedule(update_i, total_updates, warmup_frac, min_frac, decay_type="cosine"):
    """Linear warmup then decay to min_frac of peak LR."""
    warmup_updates = int(total_updates * warmup_frac)
    if update_i <= warmup_updates:
        if warmup_updates == 0:
            return 1.0
        return min_frac + (1.0 - min_frac) * (update_i / warmup_updates)
    progress = (update_i - warmup_updates) / max(1, total_updates - warmup_updates)
    return _decay(progress, 1.0, min_frac, decay_type)


def _ent_schedule(update_i, total_updates, ent_start, ent_final, decay_type="linear"):
    """Decay entropy coefficient from ent_start to ent_final."""
    frac = update_i / max(1, total_updates)
    return _decay(frac, ent_start, ent_final, decay_type)


# ============================================================
# Config loading (env YAML + PPO CLI overrides)
# ============================================================


def _load_env_cfg(path_or_str) -> dict:
    """Load an env-config dict from a YAML file or a JSON string.

    The library does not ship paper-specific configs , the caller supplies
    them. ``paper_experiments/configs/networks/*.yaml`` is the canonical
    place these live for the paper. Outside the paper, a user can pass any
    YAML or JSON dict with keys ``lambdas``, ``mu_normal``, ``holding_costs``,
    ``horizon_T``, ``k1``, ``k2``, ``beta``, ``queue_capacity``.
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


# ============================================================
# Sweep summary writer
# ============================================================


def generate_summary(base_dir):
    """Scan all subdirectories of ``base_dir`` for ``results.json`` and write
    a human-readable ``SUMMARY.txt`` alongside them."""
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
    lines.append("=" * 80)
    lines.append("SWEEP SUMMARY , Respective Slowdown PPO")
    lines.append("=" * 80)
    lines.append("")

    first = next(iter(results.values()))
    lines.append("BASELINES:")
    lines.append(f"  Random        cost_rate = {first['baselines']['random']['cost_rate']:.3f} ± {first['baselines']['random']['std']:.3f}")
    lines.append(f"  Static c*mu   cost_rate = {first['baselines']['cmu']['cost_rate']:.3f} ± {first['baselines']['cmu']['std']:.3f}")
    lines.append(f"  Reverse c*mu  cost_rate = {first['baselines']['rev_cmu']['cost_rate']:.3f} ± {first['baselines']['rev_cmu']['std']:.3f}")
    lines.append("")

    header = (f"{'Config':<20s} {'Best eval':>10s} {'Best model':>11s} {'Final':>10s} {'q1slow%':>8s} "
              f"{'scale':>6s} {'lr_pi':>8s} {'ent':>6s} {'ep/bat':>6s} {'epochs':>6s} {'hidden':>6s}")
    lines.append("PPO RESULTS (sorted by best eval):")
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    sorted_results = sorted(results.items(), key=lambda x: x[1]["best_eval"])

    for name, r in sorted_results:
        pcfg = r["ppo_config"]
        best_model_cr = r.get("ppo_best", {}).get("cost_rate", float("nan"))
        line = (f"{name:<20s} {r['best_eval']:10.3f} {best_model_cr:11.3f} {r['ppo_final']['cost_rate']:10.3f} "
                f"{100*r['ppo_final']['q1slow']:7.1f}% "
                f"{pcfg['obs_scale']:6.0f} {pcfg['lr_policy']:8.1e} {pcfg['ent_coef']:6.3f} "
                f"{pcfg['episodes_per_batch']:6d} {pcfg['update_epochs']:6d} {pcfg['hidden']:6d}")
        lines.append(line)

    lines.append("-" * len(header))
    lines.append("")

    lines.append("DETAILED RESULTS:")
    lines.append("")
    for name, r in sorted_results:
        pcfg = r["ppo_config"]
        lines.append(f"  {name}:")
        lines.append(f"    Best eval cost_rate:  {r['best_eval']:.3f}")
        if "ppo_best" in r:
            lines.append(f"    Best model cost_rate: {r['ppo_best']['cost_rate']:.3f} ± {r['ppo_best']['std']:.3f}")
            lines.append(f"    Best model q1slow%:   {100*r['ppo_best']['q1slow']:.1f}%")
        lines.append(f"    Final cost_rate:      {r['ppo_final']['cost_rate']:.3f} ± {r['ppo_final']['std']:.3f}")
        lines.append(f"    Final q1slow%:        {100*r['ppo_final']['q1slow']:.1f}%")
        lines.append(f"    obs_scale={pcfg['obs_scale']}  lr_pi={pcfg['lr_policy']}  lr_v={pcfg['lr_value']}  "
                      f"ent={pcfg['ent_coef']}  ep/batch={pcfg['episodes_per_batch']}  "
                      f"epochs={pcfg['update_epochs']}  hidden={pcfg['hidden']}  "
                      f"updates={pcfg['total_updates']}  seed={pcfg['seed']}")
        eval_costs = r["hist"]["eval_cost_rate"]
        eval_idxs = r["hist"]["eval_update_idx"]
        trajectory = "  ".join(f"u{idx}:{cost:.1f}" for idx, cost in zip(eval_idxs, eval_costs))
        lines.append(f"    Eval trajectory: {trajectory}")
        lines.append("")

    summary_text = "\n".join(lines)

    print(summary_text)

    summary_path = base_dir / "SUMMARY.txt"
    with open(summary_path, "w") as f:
        f.write(summary_text)
    print(f"\nSummary saved to {summary_path}")
