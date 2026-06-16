"""PPO trainer + experiment driver for CS2.

The trainer (:func:`ppo_train`) and the experiment driver
(:func:`run_experiment`) accept a ``work_conservation`` keyword. The two thin
shims in this package , ``experiment_ppo_work_cons.py`` and
``experiment_ppo_no_work_cons.py`` , set that flag accordingly and dispatch
into :func:`main`.

The trainer's logic (PPO loop, GAE, KL early-stopping, separate-value
training, schedules) is byte-identical to the original
``or_benchmark.cs2.train_ppo`` pre-refactor. Only:

- The PPOConfig dataclass is inlined here (previously in ``ppo_config.py``).
- The trainer + experiment driver accept ``work_conservation`` and pass it
  through to ``mask_logits`` and the env's ``cfg["work_conservation"]``.
- The CLI loads the env config from YAML (``--env-cfg-yaml``) instead of
  looking up a named scenario from SCENARIOS dict.
- ``main()`` collapses the two pre-refactor trainers (one with mask, one
  without) into a single dispatch.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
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

from .env import TwoQueueTwoServerNEnv
from .policy import ActorCritic, obs_encode, mask_logits as _mask_logits
from .baselines import (
    policy_random,
    policy_q1_priority,
    policy_q2_priority,
    make_affine_threshold_policy,
    make_q1_threshold_policy,
    make_normalized_threshold_policy,
)
from .evaluation import evaluate, simulate_trajectory
from .helper import (
    _save_single_policy_trajectories,
    save_training_plots,
    save_policy_maps,
    _lr_schedule, _ent_schedule,
    _load_env_cfg,
    generate_summary,
)


# ============================================================
# PPO defaults (PPOConfig dataclass) and shared seed constants
# ============================================================

EVAL_SEED = 500_000
TRAIN_SEED_OFFSET = 0


@dataclasses.dataclass
class PPOConfig:
    seed: int = 0
    total_updates: int = 500
    episodes_per_batch: int = 50
    update_epochs: int = 3
    gamma: float = 0.998
    lam: float = 0.99
    clip_ratio: float = 0.2
    clip_decay: bool = True
    lr_policy: float = 5e-4
    lr_value: float = 2.5e-4
    lr_value_constant: bool = True
    vf_coef: float = 1.0
    ent_coef: float = 0.05
    max_grad_norm: float = 1.0
    hidden: int = 20
    obs_scale: float = 20.0
    eval_every: int = 25
    eval_episodes: int = 500
    init_bad_bias: bool = False
    bad_action: int = 1
    bad_bias_strength: float = 4.0
    minibatch_size: int = 2048
    activation: str = "tanh"
    separate_value_training: bool = True
    value_epochs: int = 10
    value_batch_size: int = 256
    kl_target: float = 0.003
    lr_warmup_frac: float = 0.05
    lr_min_frac: float = 0.05
    lr_decay_type: str = "linear"
    ent_coef_final: float = 0.005
    ent_decay_type: str = "linear"


# ============================================================
# PPO training loop
# ============================================================
def ppo_train(env_fn, cfg: PPOConfig, out_dir=None, env_cfg=None, *, work_conservation: bool = True):
    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    if env_cfg is None:
        raise ValueError(
            "ppo_train requires env_cfg. The library does not ship default "
            "env configurations; pass an env_cfg dict (see "
            "paper_experiments/configs/networks/cs2_*.yaml for examples)."
        )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.set_num_threads(1)

    probe_env = env_fn(cfg.seed)
    probe_obs = probe_env.reset(cfg.seed)
    obs_dim = len(probe_obs)

    obs_scale = cfg.obs_scale
    model = ActorCritic(obs_dim=obs_dim, hidden=cfg.hidden, activation=cfg.activation)

    if cfg.init_bad_bias:
        with torch.no_grad():
            b = torch.zeros(2)
            bad = max(0, min(1, int(cfg.bad_action)))
            good = 1 - bad
            b[bad] = cfg.bad_bias_strength
            b[good] = -cfg.bad_bias_strength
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
        "train_batch_total_cost": [],
        "train_episode_cost_rates": [],
        "eval_update_idx": [],
        "eval_total_steps": [],
        "eval_cost_rate": [],
        "eval_total_cost": [],
        "eval_disc_return": [],
        "eval_block1_frac": [],
        "eval_block2_frac": [],
    }

    snapshots = {}
    best_eval = float("inf")
    best_state = None

    def greedy_policy(eval_env, eval_obs):
        obs = torch.tensor(obs_encode(eval_obs, obs_scale), dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(eval_env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs)
            logits = mask_logits(logits, mask)
            probs = torch.softmax(logits, dim=-1)
            return int(torch.argmax(probs, dim=-1).item())

    snapshots[0] = copy.deepcopy(model.state_dict())
    m0, s0, tc0, b10, b20, dr0 = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED, gamma=cfg.gamma)
    hist["eval_update_idx"].append(0)
    hist["eval_total_steps"].append(0)
    hist["eval_cost_rate"].append(m0)
    hist["eval_total_cost"].append(tc0)
    hist["eval_disc_return"].append(dr0)
    hist["eval_block1_frac"].append(b10)
    hist["eval_block2_frac"].append(b20)
    best_eval = m0
    best_state = copy.deepcopy(model.state_dict())
    print(f"[eval @ update 0] cost_rate={m0:.3f}  total_cost={tc0:.1f}  disc_ret={dr0:.1f}  block1%={100*b10:.1f}  block2%={100*b20:.1f}")

    if out_dir is not None:
        q_max = min(max(env_cfg["K1"], env_cfg["K2"]), 50)
        save_policy_maps(
            model, obs_scale, out_dir,
            work_conservation=work_conservation,
            title=f"{out_dir.name} (update 0)",
            q_max=q_max,
            K1=env_cfg["K1"], K2=env_cfg["K2"],
            obs_dim=obs_dim,
            update_idx=0,
        )
        ckpt_dir = Path(out_dir) / "checkpoints" / "u0000"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        with open(ckpt_dir / "results.json", "w") as f:
            json.dump({
                "update": 0, "eval_cost_rate": m0, "eval_total_cost": tc0, "eval_std": s0,
                "eval_disc_return": dr0, "eval_block1_frac": b10,
                "eval_block2_frac": b20, "best_eval": best_eval,
                "total_steps": 0,
            }, f, indent=2)
        save_policy_maps(
            model, obs_scale, ckpt_dir,
            work_conservation=work_conservation,
            title=f"{out_dir.name} (update 0)",
            q_max=q_max,
            K1=env_cfg["K1"], K2=env_cfg["K2"],
            obs_dim=obs_dim,
            filename="policy_map.png",
        )
        _save_single_policy_trajectories(
            env_fn, greedy_policy,
            name="PPO greedy — update 0",
            save_path=ckpt_dir / "trajectories.png",
            env_cfg=env_cfg,
            K1=env_cfg["K1"], K2=env_cfg["K2"],
            base_seed=EVAL_SEED,
        )

    t_start = time.time()

    for update_i in range(1, cfg.total_updates + 1):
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
        ep_total_costs = []

        for _ in range(cfg.episodes_per_batch):
            ep_seed = cfg.seed + TRAIN_SEED_OFFSET + ep_seed_counter
            ep_seed_counter += 1
            env = env_fn(ep_seed)
            obs = env.reset(ep_seed)

            while not env.done:
                obs_enc = obs_encode(obs, obs_scale)
                mask = env.valid_action_mask()
                obs_t = torch.tensor(obs_enc, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    logits, v = model(obs_t)
                    logits = mask_logits(logits, mask_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    logp = dist.log_prob(a)

                obs_next, r, done, info = env.step(int(a.item()))

                obs_buf.append(obs_enc)
                act_buf.append(int(a.item()))
                logp_buf.append(float(logp.item()))
                val_buf.append(float(v.item()))
                rew_buf.append(float(r))
                done_buf.append(float(done))
                mask_buf.append(mask)

                obs = obs_next

            ep_cost_rates.append(env.total_cost / env.T)
            ep_total_costs.append(env.total_cost)

        batch_steps = len(obs_buf)
        total_steps += batch_steps

        hist["update_idx"].append(update_i)
        hist["total_steps"].append(total_steps)
        hist["batch_steps"].append(batch_steps)
        hist["train_batch_cost_rate"].append(float(np.mean(ep_cost_rates)))
        hist["train_batch_total_cost"].append(float(np.mean(ep_total_costs)))
        hist["train_episode_cost_rates"].append(ep_cost_rates)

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

        n_samples = len(obs_arr)

        if cfg.separate_value_training:
            v_bs = cfg.value_batch_size if cfg.value_batch_size > 0 else n_samples
            for _ in range(cfg.value_epochs):
                perm_v = torch.randperm(n_samples)
                for mb_start in range(0, n_samples, v_bs):
                    mb_idx = perm_v[mb_start:mb_start + v_bs]
                    _, v = model(obs_arr[mb_idx])
                    loss_v = ((v - ret_t[mb_idx]) ** 2).mean()
                    opt_v.zero_grad()
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(model.value_parameters(), cfg.max_grad_norm)
                    opt_v.step()

        kl_early_stop = False
        entropy_value = float("nan")
        epoch_i = -1
        for epoch_i in range(cfg.update_epochs):
            perm = torch.randperm(n_samples)
            for mb_start in range(0, n_samples, cfg.minibatch_size):
                mb_idx = perm[mb_start:mb_start + cfg.minibatch_size]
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
                entropy_value = float(entropy.item())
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
        print(
            f"[update {update_i}/{cfg.total_updates}] train_cr={train_cr:.1f}  "
            f"train_total={np.mean(ep_total_costs):.1f}  batch={batch_steps}  "
            f"ent={entropy_value:.3f}  ent_c={ent_coef_now:.4f}  lr_pi={cur_lr_pi:.2e}  "
            f"clip={clip_now:.4f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s{kl_str}"
        )

        if out_dir is not None:
            save_policy_maps(
                model, obs_scale, out_dir,
                work_conservation=work_conservation,
                title=f"{out_dir.name} (update {update_i})",
                q_max=min(max(env_cfg["K1"], env_cfg["K2"]), 50),
                K1=env_cfg["K1"], K2=env_cfg["K2"],
                obs_dim=obs_dim,
                update_idx=update_i,
            )

        if update_i % cfg.eval_every == 0 or update_i == cfg.total_updates:
            snapshots[update_i] = copy.deepcopy(model.state_dict())
            m, s, tc, b1f, b2f, dr = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED, gamma=cfg.gamma)
            hist["eval_update_idx"].append(update_i)
            hist["eval_total_steps"].append(total_steps)
            hist["eval_cost_rate"].append(m)
            hist["eval_total_cost"].append(tc)
            hist["eval_disc_return"].append(dr)
            hist["eval_block1_frac"].append(b1f)
            hist["eval_block2_frac"].append(b2f)

            if m < best_eval:
                best_eval = m
                best_state = copy.deepcopy(model.state_dict())

            print(f"  >>> EVAL cost_rate={m:.3f}  total_cost={tc:.1f}  disc_ret={dr:.1f}  block1%={100*b1f:.1f}  block2%={100*b2f:.1f}  best={best_eval:.3f}")

            if out_dir is not None:
                save_training_plots(hist, out_dir, title_prefix=f"{out_dir.name}: ")
                interim = {
                    "update": update_i,
                    "best_eval": best_eval,
                    "latest_eval": m,
                    "hist": {k: v for k, v in hist.items() if k != "train_episode_cost_rates"},
                }
                with open(out_dir / "results_interim.json", "w") as f:
                    json.dump(interim, f, indent=2)
                torch.save(model.state_dict(), out_dir / "model_latest.pt")

                tag = f"u{update_i:04d}"
                ckpt_dir = Path(out_dir) / "checkpoints" / tag
                ckpt_dir.mkdir(parents=True, exist_ok=True)

                torch.save(model.state_dict(), ckpt_dir / "model.pt")

                ckpt_results = {
                    "update": update_i,
                    "eval_cost_rate": m,
                    "eval_total_cost": tc,
                    "eval_std": s,
                    "eval_disc_return": dr,
                    "eval_block1_frac": b1f,
                    "eval_block2_frac": b2f,
                    "best_eval": best_eval,
                    "total_steps": total_steps,
                    "ent_coef": ent_coef_now,
                    "lr_pi": opt_pi.param_groups[0]["lr"],
                    "clip": clip_now,
                }
                with open(ckpt_dir / "results.json", "w") as f:
                    json.dump(ckpt_results, f, indent=2)

                save_training_plots(hist, ckpt_dir, title_prefix=f"{out_dir.name} [{tag}]: ")

                q_max = min(max(env_cfg["K1"], env_cfg["K2"]), 50)
                save_policy_maps(
                    model, obs_scale, ckpt_dir,
                    work_conservation=work_conservation,
                    title=f"{out_dir.name} (update {update_i})",
                    q_max=q_max,
                    K1=env_cfg["K1"], K2=env_cfg["K2"],
                    obs_dim=obs_dim,
                    filename="policy_map.png",
                )

                _save_single_policy_trajectories(
                    env_fn, greedy_policy,
                    name=f"PPO greedy — update {update_i}",
                    save_path=ckpt_dir / "trajectories.png",
                    env_cfg=env_cfg,
                    K1=env_cfg["K1"], K2=env_cfg["K2"],
                    base_seed=EVAL_SEED,
                )

    return model, hist, snapshots, best_state, best_eval, obs_dim

# ============================================================
# Experiment driver
# ============================================================
def run_experiment(config_name, ppo_cfg, out_dir, env_config=None, *, work_conservation: bool = True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Config: {config_name}")
    print(f"Output: {out_dir}")
    print(f"{'=' * 60}")

    if env_config is None:
        raise ValueError("run_experiment requires env_config.")
    env_cfg = copy.deepcopy(env_config)
    env_cfg.setdefault('work_conservation', work_conservation)

    def env_fn(seed):
        return TwoQueueTwoServerNEnv(env_cfg, seed=seed, init_q=(0, 0))

    pi_q1 = policy_q1_priority
    pi_q2 = policy_q2_priority
    pi_aff = make_affine_threshold_policy(a=1.0, b=3.0)
    pi_norm = make_normalized_threshold_policy(a=1.0, b=0.15)
    pi_dp = make_q1_threshold_policy(threshold=2)

    n_eval = ppo_cfg.eval_episodes
    m_r, s_r, tc_r, b1_r, b2_r, _ = evaluate(env_fn, policy_random, episodes=n_eval, seed=EVAL_SEED)
    m_q1, s_q1, tc_q1, b1_q1, b2_q1, _ = evaluate(env_fn, pi_q1, episodes=n_eval, seed=EVAL_SEED)
    m_q2, s_q2, tc_q2, b1_q2, b2_q2, _ = evaluate(env_fn, pi_q2, episodes=n_eval, seed=EVAL_SEED)
    m_aff, s_aff, tc_aff, b1_aff, b2_aff, _ = evaluate(env_fn, pi_aff, episodes=n_eval, seed=EVAL_SEED)
    m_norm, s_norm, tc_norm, b1_norm, b2_norm, _ = evaluate(env_fn, pi_norm, episodes=n_eval, seed=EVAL_SEED)
    m_dp, s_dp, tc_dp, b1_dp, b2_dp, _ = evaluate(env_fn, pi_dp, episodes=n_eval, seed=EVAL_SEED)

    print(f"Random              cost_rate={m_r:.3f} ± {s_r:.3f}  total_cost={tc_r:.1f}")
    print(f"Q1 priority         cost_rate={m_q1:.3f} ± {s_q1:.3f}  total_cost={tc_q1:.1f}")
    print(f"Q2 priority         cost_rate={m_q2:.3f} ± {s_q2:.3f}  total_cost={tc_q2:.1f}")
    print(f"Affine threshold    cost_rate={m_aff:.3f} ± {s_aff:.3f}  total_cost={tc_aff:.1f}")
    print(f"Normalized thr.     cost_rate={m_norm:.3f} ± {s_norm:.3f}  total_cost={tc_norm:.1f}")
    print(f"DP threshold(q1>2) cost_rate={m_dp:.3f} ± {s_dp:.3f}  total_cost={tc_dp:.1f}")

    print("\nPPO config:")
    for k, v in asdict(ppo_cfg).items():
        print(f"  {k}: {v}")

    print("\nEnvironment config:")
    for k, v in env_cfg.items():
        print(f"  {k}: {v}")

    print("\nTraining...")
    model, hist, snapshots, best_state, best_eval_cost, obs_dim = ppo_train(
        env_fn, ppo_cfg, out_dir=out_dir, env_cfg=env_cfg,
        work_conservation=work_conservation,
    )

    mask_logits = partial(_mask_logits, work_conservation=work_conservation)
    def make_greedy(m):
        def greedy_fn(env, obs):
            obs_t = torch.tensor(obs_encode(obs, ppo_cfg.obs_scale), dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = m(obs_t)
                logits = mask_logits(logits, mask_t)
                probs = torch.softmax(logits, dim=-1)
                return int(torch.argmax(probs, dim=-1).item())
        return greedy_fn

    m_p, s_p, tc_p, b1_p, b2_p, dr_p = evaluate(env_fn, make_greedy(model), episodes=n_eval, seed=EVAL_SEED, gamma=ppo_cfg.gamma)

    best_model = ActorCritic(obs_dim=obs_dim, hidden=ppo_cfg.hidden, activation=ppo_cfg.activation)
    best_model.load_state_dict(best_state)
    best_model.eval()
    m_b, s_b, tc_b, b1_b, b2_b, dr_b = evaluate(env_fn, make_greedy(best_model), episodes=n_eval, seed=EVAL_SEED, gamma=ppo_cfg.gamma)

    print("\n=== Final results ===")
    print(f"Random              cost_rate={m_r:.3f}  total_cost={tc_r:.1f}")
    print(f"Q1 priority         cost_rate={m_q1:.3f}  total_cost={tc_q1:.1f}")
    print(f"Q2 priority         cost_rate={m_q2:.3f}  total_cost={tc_q2:.1f}")
    print(f"Affine threshold    cost_rate={m_aff:.3f}  total_cost={tc_aff:.1f}")
    print(f"Normalized thr.     cost_rate={m_norm:.3f}  total_cost={tc_norm:.1f}")
    print(f"DP threshold(q1>2) cost_rate={m_dp:.3f}  total_cost={tc_dp:.1f}")
    print(f"PPO final (greedy)  cost_rate={m_p:.3f}  total_cost={tc_p:.1f}  disc_ret={dr_p:.1f}  block1%={100*b1_p:.1f}  block2%={100*b2_p:.1f}")
    print(f"PPO best  (greedy)  cost_rate={m_b:.3f}  total_cost={tc_b:.1f}  disc_ret={dr_b:.1f}  block1%={100*b1_b:.1f}  block2%={100*b2_b:.1f}")

    results = {
        "config_name": config_name,
        "ppo_config": asdict(ppo_cfg),
        "env_config": env_cfg,
        "obs_dim": obs_dim,
        "baselines": {
            "random": {"cost_rate": m_r, "std": s_r, "total_cost": tc_r, "block1": b1_r, "block2": b2_r},
            "q1_priority": {"cost_rate": m_q1, "std": s_q1, "total_cost": tc_q1, "block1": b1_q1, "block2": b2_q1},
            "q2_priority": {"cost_rate": m_q2, "std": s_q2, "total_cost": tc_q2, "block1": b1_q2, "block2": b2_q2},
            "affine_threshold": {"cost_rate": m_aff, "std": s_aff, "total_cost": tc_aff, "block1": b1_aff, "block2": b2_aff},
            "normalized_threshold": {"cost_rate": m_norm, "std": s_norm, "total_cost": tc_norm, "block1": b1_norm, "block2": b2_norm},
            "dp_threshold_q1_2": {"cost_rate": m_dp, "std": s_dp, "total_cost": tc_dp, "block1": b1_dp, "block2": b2_dp},
        },
        "ppo_final": {
            "cost_rate": m_p,
            "std": s_p,
            "total_cost": tc_p,
            "disc_return": dr_p,
            "block1": b1_p,
            "block2": b2_p,
        },
        "ppo_best": {
            "cost_rate": m_b,
            "std": s_b,
            "total_cost": tc_b,
            "disc_return": dr_b,
            "block1": b1_b,
            "block2": b2_b,
        },
        "best_eval": min(hist["eval_cost_rate"]),
        "hist": {k: v for k, v in hist.items() if k != "train_episode_cost_rates"},
    }

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(out_dir / "hist.pkl", "wb") as f:
        pickle.dump(hist, f)

    torch.save(model.state_dict(), out_dir / "model_final.pt")
    torch.save(best_state, out_dir / "model_best.pt")
    torch.save(snapshots, out_dir / "snapshots.pt")

    save_training_plots(hist, out_dir, title_prefix=f"{config_name}: ")
    save_policy_maps(
        model, ppo_cfg.obs_scale, out_dir,
        work_conservation=work_conservation,
        title=f"{config_name} (final)",
        q_max=min(max(env_cfg["K1"], env_cfg["K2"]), 50),
        K1=env_cfg["K1"], K2=env_cfg["K2"],
        obs_dim=obs_dim,
        filename="policy_map_final.png",
    )
    save_policy_maps(
        best_model, ppo_cfg.obs_scale, out_dir,
        work_conservation=work_conservation,
        title=f"{config_name} (best)",
        q_max=min(max(env_cfg["K1"], env_cfg["K2"]), 50),
        K1=env_cfg["K1"], K2=env_cfg["K2"],
        obs_dim=obs_dim,
        filename="policy_map_best.png",
    )

    baseline_traj_dir = out_dir / "trajectories_baselines"
    baseline_traj_dir.mkdir(parents=True, exist_ok=True)
    for bl_name, bl_fn in [
        ("Random", policy_random),
        ("Q1_priority", pi_q1),
        ("Q2_priority", pi_q2),
        ("Affine_threshold", pi_aff),
        ("Normalized_threshold", pi_norm),
        ("DP_threshold_q1_22", pi_dp),
    ]:
        _save_single_policy_trajectories(
            env_fn, bl_fn, name=bl_name,
            save_path=baseline_traj_dir / f"traj_{bl_name}.png",
            env_cfg=env_cfg,
            K1=env_cfg["K1"], K2=env_cfg["K2"],
            base_seed=EVAL_SEED,
        )

    print(f"\nResults saved to {out_dir}")
    return results


# ============================================================
# CLI entry point
# ============================================================
def _add_ppo_cli_flags(parser: argparse.ArgumentParser) -> None:
    """Add one CLI flag per :class:`PPOConfig` field. Defaults come from the
    dataclass field defaults, so the user only needs to pass what they want
    to change.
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
        description="PPO trainer for the CS2 two-queue two-server N-Model.",
    )
    parser.add_argument("--env-cfg-yaml", type=str, required=True,
                        help="Path to a YAML/JSON file describing the env "
                             "(lambdas, service_rates, holding_costs, K1, K2, "
                             "horizon_T, preemptive, use_time_in_state, "
                             "arrival_profile, service_profile). See "
                             "paper_experiments/configs/networks/cs2_*.yaml.")
    parser.add_argument("--ppo-cfg-yaml", type=str, default=None,
                        help="Optional YAML file with PPOConfig overrides. "
                             "Individual --<field> flags take precedence.")
    parser.add_argument("--label", type=str, default="run",
                        help="Subdirectory label under --outdir. Defaults to 'run'.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Base output directory. Default: "
                             "<OR_BENCH_OUTPUT_ROOT or ./runs>/cs2. Pass an "
                             "explicit path to override the env var.")
    parser.add_argument("--summary", action="store_true",
                        help="Generate a SUMMARY.txt from completed runs under --outdir and exit.")
    _add_ppo_cli_flags(parser)
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else (
        Path(os.environ.get("OR_BENCH_OUTPUT_ROOT", "./runs")).expanduser().resolve() / "cs2"
    )

    if args.summary:
        generate_summary(outdir)
        return

    env_config = _load_env_cfg(args.env_cfg_yaml)
    print(f"Environment: {args.env_cfg_yaml}  K1={env_config['K1']}  K2={env_config['K2']}  "
          f"T={env_config['horizon_T']}  preemptive={env_config.get('preemptive', True)}")

    ppo_cfg = _build_ppo_config_from_args(args)
    out_dir = outdir / args.label
    run_experiment(args.label, ppo_cfg, out_dir, env_config=env_config,
                   work_conservation=work_conservation)


if __name__ == "__main__":
    main()
