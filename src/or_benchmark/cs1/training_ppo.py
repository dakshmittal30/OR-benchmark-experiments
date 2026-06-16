"""PPO trainer + experiment driver for CS1.

The trainer (:func:`ppo_train`) and the experiment driver
(:func:`run_experiment`) accept a ``work_conservation`` keyword. The two thin
shims in this package , ``experiment_ppo_work_cons.py`` and
``experiment_ppo_no_work_cons.py`` , set that flag accordingly and dispatch
into :func:`main`.

All call sites of :func:`mask_logits` are unchanged from the original
trainer; each function shadows the import with a local partial so the inner
loops do not need to thread the flag.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import pickle
import random
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .env import TwoClassAsymmetricSlowdownEnv
from .policy import ActorCritic, obs_encode, mask_logits as _mask_logits
from .baselines import policy_random, make_static_cmu_policy, make_reverse_cmu_policy
from .evaluation import evaluate, simulate_trajectory
from .helper import (
    _save_single_policy_trajectories,
    save_trajectory_plots, save_training_plots,
    save_policy_maps, save_policy_evolution,
    _lr_schedule, _ent_schedule,
    _load_env_cfg,
    generate_summary,
)


# ============================================================
# PPO defaults (PPOConfig dataclass) and shared seed constants
# ============================================================

# Constants shared between training and evaluation.
EVAL_SEED = 500_000        # eval seeds: 500_000 .. 500_000+eval_episodes-1
TRAIN_SEED_OFFSET = 0      # training seeds: seed + 0, seed + 1, ...
BASELINE_EVAL_SEED = EVAL_SEED  # baselines use the exact same eval seeds


@dataclasses.dataclass
class PPOConfig:
    seed: int = 0
    total_updates: int = 500
    episodes_per_batch: int = 50
    update_epochs: int = 3
    gamma: float = 0.998
    lam: float = 0.99
    clip_ratio: float = 0.2
    clip_decay: bool = False            # decay clip as 0.2*max(alpha,0.01)
    lr_policy: float = 1e-4
    lr_value: float = 3e-4
    lr_value_constant: bool = False     # if True, keep value LR constant
    vf_coef: float = 1.0
    ent_coef: float = 0.05
    max_grad_norm: float = 1.0
    hidden: int = 64
    obs_scale: float = 20.0
    eval_every: int = 25
    eval_episodes: int = 500
    init_bad_bias: bool = False
    bad_action: int = 1
    bad_bias_strength: float = 4.0
    minibatch_size: int = 1024           # 0 = full-batch, >0 = minibatch SGD
    activation: str = "tanh"           # "tanh" or "relu"
    # Separate value training
    separate_value_training: bool = True   # paper trains value separately
    value_epochs: int = 10             # epochs for separate value training
    value_batch_size: int = 256        # batch size for separate value training
    # KL early stopping
    kl_target: float = 0.003          # paper: 0.003, 0 = disabled
    # LR schedule: warmup then decay
    lr_warmup_frac: float = 0.05       # fraction of total_updates for warmup
    lr_min_frac: float = 0.01          # minimum LR as fraction of peak LR
    lr_decay_type: str = "cosine"      # "cosine", "linear", or "constant"
    # Entropy schedule
    ent_coef_final: float = 0.005      # entropy coef at end of training
    ent_decay_type: str = "linear"     # "cosine", "linear", or "constant"


def ppo_train(env_fn, cfg: "PPOConfig", out_dir=None, env_cfg=None, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    if env_cfg is None:
        raise ValueError(
            "ppo_train requires env_cfg. The library does not ship default env "
            "configurations; pass an env_cfg dict (see paper_experiments/configs/"
            "networks/*.yaml for canonical examples)."
        )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.set_num_threads(1)

    obs_scale = cfg.obs_scale
    model = ActorCritic(hidden=cfg.hidden, activation=cfg.activation)

    if cfg.init_bad_bias:
        with torch.no_grad():
            b = torch.zeros(3)
            b[cfg.bad_action] = cfg.bad_bias_strength
            b[1 - cfg.bad_action] = -cfg.bad_bias_strength
            b[2] = -10.0
            model.pi.bias.copy_(b)

    opt_pi = optim.Adam(model.policy_parameters(), lr=cfg.lr_policy)
    opt_v = optim.Adam(model.value_parameters(), lr=cfg.lr_value)

    total_steps = 0
    ep_seed_counter = 0

    hist = {
        "update_idx": [],
        "total_steps": [],
        "batch_steps": [],
        "train_batch_cost_rate": [],
        "train_episode_cost_rates": [],
        "eval_update_idx": [],
        "eval_total_steps": [],
        "eval_cost_rate": [],
        "eval_disc_return": [],
        "eval_q1slow_frac": [],
        "eval_q2slow_frac": [],
        "eval_bothslow_frac": [],
    }

    snapshots = {}
    best_eval = float("inf")
    best_state = None

    def greedy_policy(eval_env, eval_q):
        obs = torch.tensor(obs_encode(eval_q, obs_scale), dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(eval_env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs)
            logits = mask_logits(logits, mask)
            probs = torch.softmax(logits, dim=-1)
            return int(torch.argmax(probs, dim=-1).item())

    # Initial eval
    snapshots[0] = copy.deepcopy(model.state_dict())
    m0, s0, q1s0, q2s0, bs0, dr0 = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED, gamma=cfg.gamma)
    hist["eval_update_idx"].append(0)
    hist["eval_total_steps"].append(0)
    hist["eval_cost_rate"].append(m0)
    hist["eval_disc_return"].append(dr0)
    hist["eval_q1slow_frac"].append(q1s0)
    hist["eval_q2slow_frac"].append(q2s0)
    hist["eval_bothslow_frac"].append(bs0)
    best_eval = m0
    best_state = copy.deepcopy(model.state_dict())
    print(f"[eval @ update 0] cost_rate={m0:.3f}  disc_ret={dr0:.1f}  q1slow%={100*q1s0:.1f}  q2slow%={100*q2s0:.1f}")

    # Save initial checkpoint
    if out_dir is not None:
        tag = "u0000"
        ckpt_dir = Path(out_dir) / "checkpoints" / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        ckpt_results = {
            "update": 0, "eval_cost_rate": m0, "eval_std": s0,
            "eval_disc_return": dr0, "eval_q1slow_frac": q1s0,
            "eval_q2slow_frac": q2s0, "eval_bothslow_frac": bs0,
            "best_eval": best_eval, "total_steps": 0,
        }
        with open(ckpt_dir / "results.json", "w") as f:
            json.dump(ckpt_results, f, indent=2)
        save_policy_maps(model, obs_scale, ckpt_dir,
                         title=f"{out_dir.name} (update 0)", q_max=50,
                         k1=env_cfg["k1"], k2=env_cfg["k2"],
                         filename="policy_map.png", work_conservation=work_conservation)
        _save_single_policy_trajectories(
            env_fn, greedy_policy,
            name="PPO greedy — update 0",
            save_path=ckpt_dir / "trajectories.png",
            k1=env_cfg["k1"], k2=env_cfg["k2"],
            base_seed=EVAL_SEED,
        )

    t_start = time.time()

    for update_i in range(1, cfg.total_updates + 1):
        # --- LR, clip, and entropy schedules ---
        alpha = 1.0 - (update_i / cfg.total_updates)
        lr_mult = _lr_schedule(update_i, cfg.total_updates, cfg.lr_warmup_frac, cfg.lr_min_frac, cfg.lr_decay_type)
        for pg in opt_pi.param_groups:
            pg["lr"] = cfg.lr_policy * lr_mult
        if not cfg.lr_value_constant:
            for pg in opt_v.param_groups:
                pg["lr"] = cfg.lr_value * lr_mult
        clip_now = cfg.clip_ratio * max(alpha, 0.01) if cfg.clip_decay else cfg.clip_ratio
        ent_coef_now = _ent_schedule(update_i, cfg.total_updates, cfg.ent_coef, cfg.ent_coef_final, cfg.ent_decay_type)

        obs_buf, act_buf, logp_buf, val_buf = [], [], [], []
        rew_buf, done_buf, mask_buf = [], [], []
        ep_cost_rates = []

        for ep_j in range(cfg.episodes_per_batch):
            ep_seed = cfg.seed + TRAIN_SEED_OFFSET + ep_seed_counter
            ep_seed_counter += 1
            env = env_fn(ep_seed)
            q = env.reset(ep_seed)

            while not env.done:
                obs = obs_encode(q, obs_scale)
                mask = env.valid_action_mask()
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, v = model(obs_t)
                    logits = mask_logits(logits, mask_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    logp = dist.log_prob(a)
                q_next, r, done, info = env.step(int(a.item()))
                obs_buf.append(obs)
                act_buf.append(int(a.item()))
                logp_buf.append(float(logp.item()))
                val_buf.append(float(v.item()))
                rew_buf.append(float(r))
                done_buf.append(float(done))
                mask_buf.append(mask)
                q = q_next

            ep_cost_rates.append(env.total_cost / env.T)

        batch_steps = len(obs_buf)
        total_steps += batch_steps

        hist["update_idx"].append(update_i)
        hist["total_steps"].append(total_steps)
        hist["batch_steps"].append(batch_steps)
        hist["train_batch_cost_rate"].append(float(np.mean(ep_cost_rates)))
        hist["train_episode_cost_rates"].append(ep_cost_rates)

        # GAE
        obs_arr = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        act_arr = torch.tensor(np.array(act_buf), dtype=torch.int64)
        logp_old = torch.tensor(np.array(logp_buf), dtype=torch.float32)
        val_old = torch.tensor(np.array(val_buf), dtype=torch.float32)
        mask_arr = torch.tensor(np.array(mask_buf), dtype=torch.float32)
        rew = np.array(rew_buf, dtype=np.float32)
        done_arr = np.array(done_buf, dtype=np.float32)

        adv = np.zeros_like(rew, dtype=np.float32)
        lastgaelam = 0.0
        for t in reversed(range(len(rew))):
            if t == len(rew) - 1:
                nextvalue = 0.0
            else:
                nextvalue = float(val_old[t + 1].item())
            nonterminal = 1.0 - done_arr[t]
            delta = rew[t] + cfg.gamma * nextvalue * nonterminal - float(val_old[t].item())
            lastgaelam = delta + cfg.gamma * cfg.lam * nonterminal * lastgaelam
            adv[t] = lastgaelam

        ret = adv + val_old.numpy()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        adv_t = torch.tensor(adv, dtype=torch.float32)
        ret_t = torch.tensor(ret, dtype=torch.float32)

        # PPO update (with optional minibatching)
        n_samples = len(obs_arr)
        use_minibatch = cfg.minibatch_size > 0 and cfg.minibatch_size < n_samples
        pi_mb_size = cfg.minibatch_size if use_minibatch else n_samples

        # --- Separate value training ---
        if cfg.separate_value_training:
            v_bs = cfg.value_batch_size if cfg.value_batch_size > 0 else n_samples
            for v_epoch in range(cfg.value_epochs):
                perm_v = torch.randperm(n_samples)
                for mb_start in range(0, n_samples, v_bs):
                    mb_idx = perm_v[mb_start:mb_start + v_bs]
                    _, v = model(obs_arr[mb_idx])
                    loss_v = ((v - ret_t[mb_idx]) ** 2).mean()
                    opt_v.zero_grad()
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(model.value_parameters(), cfg.max_grad_norm)
                    opt_v.step()

        # --- Policy training (with optional KL early stopping) ---
        kl_early_stop = False
        for epoch_i in range(cfg.update_epochs):
            perm = torch.randperm(n_samples)
            for mb_start in range(0, n_samples, pi_mb_size):
                mb_idx = perm[mb_start:mb_start + pi_mb_size]
                mb_obs = obs_arr[mb_idx]
                mb_act = act_arr[mb_idx]
                mb_logp_old = logp_old[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_ret = ret_t[mb_idx]
                mb_mask = mask_arr[mb_idx]

                logits, v = model(mb_obs)
                logits = mask_logits(logits, mb_mask)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()
                ratio = torch.exp(logp - mb_logp_old)
                clipped = torch.clamp(ratio, 1 - clip_now, 1 + clip_now) * mb_adv
                loss_pi = -(torch.min(ratio * mb_adv, clipped)).mean()

                if cfg.separate_value_training:
                    loss = loss_pi - ent_coef_now * entropy
                else:
                    loss_v = ((v - mb_ret) ** 2).mean()
                    loss = loss_pi + cfg.vf_coef * loss_v - ent_coef_now * entropy

                opt_pi.zero_grad()
                if not cfg.separate_value_training:
                    opt_v.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt_pi.step()
                if not cfg.separate_value_training:
                    opt_v.step()

            # KL early stopping: check after each full epoch
            if cfg.kl_target > 0:
                with torch.no_grad():
                    logits_new, _ = model(obs_arr)
                    logits_new = mask_logits(logits_new, mask_arr)
                    dist_new = torch.distributions.Categorical(logits=logits_new)
                    logp_new = dist_new.log_prob(act_arr)
                    kl = (logp_old - logp_new).mean().item()
                    if kl > cfg.kl_target * 3:
                        kl_early_stop = True
                        break

        elapsed = time.time() - t_start
        eta = elapsed / update_i * (cfg.total_updates - update_i)
        train_cr = np.mean(ep_cost_rates)
        cur_lr_pi = opt_pi.param_groups[0]["lr"]
        kl_str = f"  KL_STOP@ep{epoch_i}" if kl_early_stop else ""
        print(f"[update {update_i}/{cfg.total_updates}] train_cr={train_cr:.1f}  batch={batch_steps}  ent={entropy.item():.3f}  ent_c={ent_coef_now:.4f}  lr_pi={cur_lr_pi:.2e}  clip={clip_now:.4f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s{kl_str}")

        # Eval
        if update_i % cfg.eval_every == 0 or update_i == cfg.total_updates:
            snapshots[update_i] = copy.deepcopy(model.state_dict())
            m, s, q1sf, q2sf, bsf, dr = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED, gamma=cfg.gamma)
            hist["eval_update_idx"].append(update_i)
            hist["eval_total_steps"].append(total_steps)
            hist["eval_cost_rate"].append(m)
            hist["eval_disc_return"].append(dr)
            hist["eval_q1slow_frac"].append(q1sf)
            hist["eval_q2slow_frac"].append(q2sf)
            hist["eval_bothslow_frac"].append(bsf)
            if m < best_eval:
                best_eval = m
                best_state = copy.deepcopy(model.state_dict())
            print(f"  >>> EVAL cost_rate={m:.3f}  disc_ret={dr:.1f}  q1slow%={100*q1sf:.1f}  best={best_eval:.3f}")

            # Save intermediate results continuously
            if out_dir is not None:
                save_training_plots(hist, out_dir, title_prefix=f"{out_dir.name}: ")
                save_policy_maps(model, obs_scale, out_dir,
                                 title=f"{out_dir.name} (update {update_i})", q_max=50,
                                 k1=env_cfg["k1"], k2=env_cfg["k2"], work_conservation=work_conservation)
                # Save intermediate results.json
                interim = {
                    "update": update_i,
                    "best_eval": best_eval,
                    "latest_eval": m,
                    "hist": {k: v for k, v in hist.items() if k != "train_episode_cost_rates"},
                }
                with open(out_dir / "results_interim.json", "w") as f:
                    json.dump(interim, f, indent=2)
                torch.save(model.state_dict(), out_dir / "model_latest.pt")

                # Save per-checkpoint copies (never overwritten)
                tag = f"u{update_i:04d}"
                ckpt_dir = Path(out_dir) / "checkpoints" / tag
                ckpt_dir.mkdir(parents=True, exist_ok=True)

                # Model weights
                torch.save(model.state_dict(), ckpt_dir / "model.pt")

                # Results snapshot
                ckpt_results = {
                    "update": update_i,
                    "eval_cost_rate": m,
                    "eval_std": s,
                    "eval_disc_return": dr,
                    "eval_q1slow_frac": q1sf,
                    "eval_q2slow_frac": q2sf,
                    "eval_bothslow_frac": bsf,
                    "best_eval": best_eval,
                    "total_steps": total_steps,
                    "ent_coef": ent_coef_now,
                    "lr_pi": opt_pi.param_groups[0]["lr"],
                    "clip": clip_now,
                }
                with open(ckpt_dir / "results.json", "w") as f:
                    json.dump(ckpt_results, f, indent=2)

                # Training plots (snapshot of progress so far)
                save_training_plots(hist, ckpt_dir, title_prefix=f"{out_dir.name} [{tag}]: ")

                # Policy maps
                save_policy_maps(
                    model, obs_scale, ckpt_dir,
                    title=f"{out_dir.name} (update {update_i})",
                    q_max=50, k1=env_cfg["k1"],
                    k2=env_cfg["k2"],
                    filename="policy_map.png",
                 work_conservation=work_conservation)

                # Trajectory plots
                _save_single_policy_trajectories(
                    env_fn, greedy_policy,
                    name=f"PPO greedy — update {update_i}",
                    save_path=ckpt_dir / "trajectories.png",
                    k1=env_cfg["k1"], k2=env_cfg["k2"],
                    base_seed=EVAL_SEED,
                )

    return model, hist, snapshots, best_state, best_eval


# ============================================================
# Plotting (saves to files)
# ============================================================

def run_experiment(config_name, ppo_cfg, out_dir, env_config=None, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"Output: {out_dir}")
    print(f"{'='*60}")

    if env_config is None:
        raise ValueError(
            "run_experiment requires env_config. The library does not ship "
            "default env configurations; pass an env_config dict."
        )
    env_cfg = copy.deepcopy(env_config)

    def env_fn(seed):
        return TwoClassAsymmetricSlowdownEnv(env_cfg, seed=seed, init_q=(0, 0))

    # Baselines
    pi_cmu = make_static_cmu_policy(env_cfg["holding_costs"], env_cfg["mu_normal"])
    pi_rev_cmu = make_reverse_cmu_policy(env_cfg["holding_costs"], env_cfg["mu_normal"])

    n_eval = ppo_cfg.eval_episodes
    m_r, s_r, q1r, q2r, br, _ = evaluate(env_fn, policy_random, episodes=n_eval, seed=EVAL_SEED)
    m_c, s_c, q1c, q2c, bc, _ = evaluate(env_fn, pi_cmu, episodes=n_eval, seed=EVAL_SEED)
    m_rc, s_rc, q1rc, q2rc, brc, _ = evaluate(env_fn, pi_rev_cmu, episodes=n_eval, seed=EVAL_SEED)

    print(f"Random        cost_rate={m_r:.3f} ± {s_r:.3f}")
    print(f"Static c*mu   cost_rate={m_c:.3f} ± {s_c:.3f}")
    print(f"Reverse c*mu  cost_rate={m_rc:.3f} ± {s_rc:.3f}")

    # PPO config summary
    print(f"\nPPO config:")
    for k, v in asdict(ppo_cfg).items():
        print(f"  {k}: {v}")

    # Train
    print(f"\nTraining...")
    # Inject work-conservation flag into env_cfg so the env honours it during step().
    env_cfg = dict(env_cfg) if env_cfg is not None else {}
    env_cfg.setdefault('work_conservation', work_conservation)
    model, hist, snapshots, best_state, best_eval_cr = ppo_train(
        env_fn, ppo_cfg, out_dir=out_dir, env_cfg=env_cfg,
        work_conservation=work_conservation,
    )

    # Helper for greedy eval with a given model
    def make_greedy(m):
        def ppo_greedy(env, q):
            obs = torch.tensor(obs_encode(q, ppo_cfg.obs_scale), dtype=torch.float32).unsqueeze(0)
            mask = torch.tensor(env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = m(obs)
                logits = mask_logits(logits, mask)
                probs = torch.softmax(logits, dim=-1)
                return int(torch.argmax(probs, dim=-1).item())
        return ppo_greedy

    # Eval final model
    m_p, s_p, q1p, q2p, bp, dr_p = evaluate(env_fn, make_greedy(model), episodes=n_eval, seed=EVAL_SEED, gamma=ppo_cfg.gamma)

    # Eval best model
    best_model = ActorCritic(hidden=ppo_cfg.hidden, activation=ppo_cfg.activation)
    best_model.load_state_dict(best_state)
    best_model.eval()
    m_b, s_b, q1b, q2b, bb, dr_b = evaluate(env_fn, make_greedy(best_model), episodes=n_eval, seed=EVAL_SEED, gamma=ppo_cfg.gamma)

    print(f"\n=== Final results ===")
    print(f"Random        cost_rate={m_r:.3f}")
    print(f"Static c*mu   cost_rate={m_c:.3f}")
    print(f"Reverse c*mu  cost_rate={m_rc:.3f}")
    print(f"PPO (final)   cost_rate={m_p:.3f}  disc_ret={dr_p:.1f}  q1slow%={100*q1p:.1f}")
    print(f"PPO (best)    cost_rate={m_b:.3f}  disc_ret={dr_b:.1f}  q1slow%={100*q1b:.1f}")

    # Save results
    results = {
        "config_name": config_name,
        "ppo_config": asdict(ppo_cfg),
        "env_config": env_cfg,
        "baselines": {
            "random": {"cost_rate": m_r, "std": s_r},
            "cmu": {"cost_rate": m_c, "std": s_c},
            "rev_cmu": {"cost_rate": m_rc, "std": s_rc},
        },
        "ppo_final": {
            "cost_rate": m_p, "std": s_p, "disc_return": dr_p,
            "q1slow": q1p, "q2slow": q2p, "bothslow": bp,
        },
        "ppo_best": {
            "cost_rate": m_b, "std": s_b, "disc_return": dr_b,
            "q1slow": q1b, "q2slow": q2b, "bothslow": bb,
        },
        "best_eval": best_eval_cr,
        "hist": {k: v for k, v in hist.items() if k != "train_episode_cost_rates"},
    }

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(out_dir / "hist.pkl", "wb") as f:
        pickle.dump(hist, f)

    torch.save(model.state_dict(), out_dir / "model_final.pt")
    torch.save(best_state, out_dir / "model_best.pt")
    torch.save(snapshots, out_dir / "snapshots.pt")

    # Save plots for both final and best models
    save_training_plots(hist, out_dir, title_prefix=f"{config_name}: ")
    save_policy_maps(model, ppo_cfg.obs_scale, out_dir,
                     title=f"{config_name} (final)", q_max=50, k1=env_cfg["k1"],
                     k2=env_cfg["k2"], filename="policy_map_final.png", work_conservation=work_conservation)
    save_policy_maps(best_model, ppo_cfg.obs_scale, out_dir,
                     title=f"{config_name} (best)", q_max=50, k1=env_cfg["k1"],
                     k2=env_cfg["k2"], filename="policy_map_best.png", work_conservation=work_conservation)
    save_policy_evolution(snapshots, ppo_cfg.obs_scale, out_dir,
                          hidden=ppo_cfg.hidden, q_max=50, k1=env_cfg["k1"],
                          k2=env_cfg["k2"], activation=ppo_cfg.activation, work_conservation=work_conservation)

    # Queue trajectory plots: baselines + PPO at each eval snapshot
    baseline_policies = [
        ("Random", policy_random),
        ("Static c*mu", pi_cmu),
        ("Reverse c*mu", pi_rev_cmu),
    ]
    save_trajectory_plots(env_fn, baseline_policies, snapshots, ppo_cfg.obs_scale,
                          hidden=ppo_cfg.hidden, out_dir=out_dir, k1=env_cfg["k1"],
                          k2=env_cfg["k2"], activation=ppo_cfg.activation, work_conservation=work_conservation)

    print(f"\nResults saved to {out_dir}")
    return results


def _add_ppo_cli_flags(parser: argparse.ArgumentParser) -> None:
    """Add one CLI flag per :class:`PPOConfig` field so individual overrides
    can be passed on the command line. Defaults come from the dataclass
    field defaults, so the user only needs to pass what they want to change.
    """
    for f in dataclasses.fields(PPOConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool or isinstance(f.default, bool):
            parser.add_argument(flag, dest=f.name, type=lambda s: s.lower() in ("1", "true", "yes", "y"),
                                default=None, help=f"PPOConfig.{f.name} (default {f.default})")
        else:
            parser.add_argument(flag, dest=f.name, type=type(f.default),
                                default=None, help=f"PPOConfig.{f.name} (default {f.default})")


def _build_ppo_config_from_args(args) -> "PPOConfig":
    """Construct a :class:`PPOConfig` from CLI overrides, optionally seeded
    by a YAML file. Caller is expected to have populated ``args`` via the
    parser configured by :func:`_add_ppo_cli_flags`.
    """
    cfg_dict = {}
    if args.ppo_cfg_yaml:
        path = Path(args.ppo_cfg_yaml)
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "PyYAML is required to load --ppo-cfg-yaml. Install with `pip install pyyaml`."
            ) from e
        cfg_dict.update(yaml.safe_load(path.read_text()) or {})
    for f in dataclasses.fields(PPOConfig):
        v = getattr(args, f.name, None)
        if v is not None:
            cfg_dict[f.name] = v
    return PPOConfig(**cfg_dict)


def main(*, work_conservation: bool = True):
    parser = argparse.ArgumentParser(
        description="PPO trainer for the CS1 two-class single-server queue.",
    )
    parser.add_argument("--env-cfg-yaml", type=str, required=True,
                        help="Path to a YAML/JSON file describing the env "
                             "(lambdas, mu_normal, holding_costs, horizon_T, "
                             "k1, k2, beta, queue_capacity). See "
                             "paper_experiments/configs/networks/*.yaml.")
    parser.add_argument("--ppo-cfg-yaml", type=str, default=None,
                        help="Optional YAML file with PPOConfig overrides. "
                             "Individual --<field> flags take precedence.")
    parser.add_argument("--label", type=str, default="run",
                        help="Subdirectory label under --outdir. Defaults to 'run'.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Base output directory. Default: "
                             "<OR_BENCH_OUTPUT_ROOT or ./runs>/cs1. Pass an "
                             "explicit path to override the env var.")
    parser.add_argument("--summary", action="store_true",
                        help="Generate a SUMMARY.txt from completed runs under --outdir and exit.")
    _add_ppo_cli_flags(parser)
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else (
        Path(os.environ.get("OR_BENCH_OUTPUT_ROOT", "./runs")).expanduser().resolve() / "cs1"
    )

    if args.summary:
        generate_summary(outdir)
        return

    env_config = _load_env_cfg(args.env_cfg_yaml)
    print(f"Environment: {args.env_cfg_yaml}  k1={env_config['k1']}  k2={env_config['k2']}  "
          f"cap={env_config.get('queue_capacity', 100)}")

    ppo_cfg = _build_ppo_config_from_args(args)
    out_dir = outdir / args.label
    run_experiment(args.label, ppo_cfg, out_dir, env_config=env_config,
                   work_conservation=work_conservation)


if __name__ == "__main__":
    main()
