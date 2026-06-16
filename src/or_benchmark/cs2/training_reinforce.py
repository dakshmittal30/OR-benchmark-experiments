"""REINFORCE trainer + experiment driver for CS2.

The trainer (:func:`reinforce_train`) and the experiment driver
(:func:`run_experiment`) accept a ``with_baseline`` keyword. The two thin
shims in this package , ``experiment_reinforce_baseline.py`` and
``experiment_reinforce_nobaseline.py`` , set that flag accordingly and
dispatch into :func:`main`.

The training-loop body (rollouts + Monte-Carlo return-to-go + policy
gradient update) is the same as the original
``or_benchmark.cs2.other_algorithms.train_reinforce.train_reinforce``. The
two variants differ in exactly one block:

- ``with_baseline=True``  , subtract the batch mean of episode returns
  from the per-step return-to-go before computing the policy gradient.
- ``with_baseline=False`` , use the raw return-to-go.

Both variants are mask-aware: at sampling time the policy never picks an
infeasible action (so the env's silent feasibility fallback can't bias
credit assignment). They reuse the env, baseline policies, evaluation
helper, and policy network from the parent :mod:`or_benchmark.cs2` package.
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

from .env import TwoQueueTwoServerNEnv
from .policy import PolicyNet, obs_encode, mask_logits as _mask_logits
from .baselines import (
    policy_random,
    policy_q1_priority,
    policy_q2_priority,
)
from .evaluation import evaluate
from .helper import _load_env_cfg


# Match the eval-seed convention used by training_ppo so the baseline
# numbers are comparable across runs.
EVAL_SEED = 500_000


@dataclasses.dataclass
class ReinforceConfig:
    seed: int = 0
    total_updates: int = 500
    batch_episodes: int = 50
    lr: float = 5e-4
    hidden: int = 64
    activation: str = "relu"      # ReLU matches the paper's REINFORCE network
    gamma: float = 1.0
    obs_scale: float = 20.0
    max_grad_norm: float = 1.0
    eval_every: int = 25
    eval_episodes: int = 200


def reinforce_train(env_fn, cfg: "ReinforceConfig", env_cfg=None, out_dir=None, *,
                    with_baseline: bool = True):
    """Vanilla REINFORCE for CS2 N-Model. Mask-aware sampling; one toggle
    (``with_baseline``) selects between batch-mean variance reduction and
    raw return-to-go.
    """
    if env_cfg is None:
        raise ValueError(
            "reinforce_train requires env_cfg. The library does not ship "
            "default env configurations; pass an env_cfg dict (see "
            "paper_experiments/configs/networks/cs2_*.yaml for examples)."
        )
    mask_logits_fn = partial(_mask_logits, work_conservation=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.set_num_threads(1)

    # Determine obs_dim from a probe reset (depends on use_time_in_state)
    probe_env = TwoQueueTwoServerNEnv(env_cfg, seed=cfg.seed, init_q=(0, 0))
    probe_obs = probe_env.reset(cfg.seed)
    obs_dim = len(probe_obs)

    model = PolicyNet(obs_dim=obs_dim, hidden=cfg.hidden, activation=cfg.activation)
    opt = optim.Adam(model.parameters(), lr=cfg.lr)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    hist = {
        "update_idx": [], "train_cost_rate": [],
        "eval_update_idx": [], "eval_cost_rate": [], "eval_cost_std": [],
    }

    def greedy_policy(env, obs):
        obs_t = torch.tensor(obs_encode(obs, cfg.obs_scale), dtype=torch.float32).unsqueeze(0)
        mask_t = torch.tensor(env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs_t)
            logits = mask_logits_fn(logits, mask_t)
            return int(torch.argmax(torch.softmax(logits, dim=-1), dim=-1).item())

    tag = "with_baseline" if with_baseline else "no_baseline"
    m0, s0, *_ = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED)
    hist["eval_update_idx"].append(0)
    hist["eval_cost_rate"].append(m0)
    hist["eval_cost_std"].append(s0)
    print(f"[reinforce/{tag} @ 0] eval={m0:.3f} ± {s0:.3f}")

    ep_seed_counter = 0
    t0 = time.time()
    for u in range(1, cfg.total_updates + 1):
        ep_obs, ep_act, ep_logp, ep_mask, ep_rew_to_go, ep_returns = [], [], [], [], [], []
        ep_cost_rates = []
        for _ in range(cfg.batch_episodes):
            ep_seed = cfg.seed * 1_000_000 + u * 10_000 + ep_seed_counter
            ep_seed_counter += 1
            env = env_fn(ep_seed)
            obs = env.reset(ep_seed)

            obs_buf, act_buf, logp_buf, mask_buf, rew_buf = [], [], [], [], []
            while not env.done:
                obs_enc = obs_encode(obs, cfg.obs_scale)
                mask = env.valid_action_mask()
                obs_t = torch.tensor(obs_enc, dtype=torch.float32).unsqueeze(0)
                mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, _ = model(obs_t)
                    logits = mask_logits_fn(logits, mask_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    logp = dist.log_prob(a)
                obs_buf.append(obs_enc)
                act_buf.append(int(a.item()))
                logp_buf.append(float(logp.item()))
                mask_buf.append(mask)
                obs, r, done, info = env.step(int(a.item()))
                rew_buf.append(float(r))

            # Monte-Carlo return-to-go (gamma-discounted)
            n = len(rew_buf)
            R = np.zeros(n, dtype=np.float32)
            running = 0.0
            for t in reversed(range(n)):
                running = rew_buf[t] + cfg.gamma * running
                R[t] = running
            ep_obs.extend(obs_buf)
            ep_act.extend(act_buf)
            ep_logp.extend(logp_buf)
            ep_mask.extend(mask_buf)
            ep_rew_to_go.extend(R.tolist())
            ep_returns.append(float(np.sum(rew_buf)))
            ep_cost_rates.append(env.total_cost / env.T)

        obs_arr = torch.tensor(np.array(ep_obs), dtype=torch.float32)
        act_arr = torch.tensor(np.array(ep_act), dtype=torch.int64)
        mask_arr = torch.tensor(np.array(ep_mask), dtype=torch.float32)
        R_arr = torch.tensor(np.array(ep_rew_to_go), dtype=torch.float32)

        # The ONLY block that differs between the two variants.
        if with_baseline:
            baseline = float(np.mean(ep_returns))
            advantages = R_arr - baseline
        else:
            advantages = R_arr

        logits, _ = model(obs_arr)
        logits = mask_logits_fn(logits, mask_arr)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(act_arr)
        loss = -(logp * advantages).mean()

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()

        hist["update_idx"].append(u)
        hist["train_cost_rate"].append(float(np.mean(ep_cost_rates)))

        if u % cfg.eval_every == 0 or u == cfg.total_updates:
            m, s, *_ = evaluate(env_fn, greedy_policy, episodes=cfg.eval_episodes, seed=EVAL_SEED)
            hist["eval_update_idx"].append(u)
            hist["eval_cost_rate"].append(m)
            hist["eval_cost_std"].append(s)
            elapsed = time.time() - t0
            eta = (elapsed / u) * (cfg.total_updates - u)
            print(f"[reinforce/{tag} @ {u:4d}] train_cr={np.mean(ep_cost_rates):.2f}  "
                  f"eval={m:.3f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    return model, hist


def run_experiment(label, cfg: "ReinforceConfig", out_dir, env_config=None, *,
                   with_baseline: bool = True):
    if env_config is None:
        raise ValueError("run_experiment requires env_config.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = copy.deepcopy(env_config)

    print(f"\n{'='*60}")
    print(f"Config: {label}  (with_baseline={with_baseline})")
    print(f"Output: {out_dir}")
    print(f"{'='*60}")

    def env_fn(seed):
        return TwoQueueTwoServerNEnv(env_cfg, seed=seed, init_q=(0, 0))

    n_eval = cfg.eval_episodes
    m_r, s_r, tc_r, b1_r, b2_r, _ = evaluate(env_fn, policy_random, episodes=n_eval, seed=EVAL_SEED)
    m_q1, s_q1, tc_q1, b1_q1, b2_q1, _ = evaluate(env_fn, policy_q1_priority, episodes=n_eval, seed=EVAL_SEED)
    m_q2, s_q2, tc_q2, b1_q2, b2_q2, _ = evaluate(env_fn, policy_q2_priority, episodes=n_eval, seed=EVAL_SEED)
    baselines_dict = {
        "random":      {"cost_rate": m_r,  "std": s_r,  "total_cost": tc_r},
        "q1_priority": {"cost_rate": m_q1, "std": s_q1, "total_cost": tc_q1},
        "q2_priority": {"cost_rate": m_q2, "std": s_q2, "total_cost": tc_q2},
    }
    print(f"Random        cost_rate={m_r:.3f} ± {s_r:.3f}")
    print(f"Q1 priority   cost_rate={m_q1:.3f} ± {s_q1:.3f}")
    print(f"Q2 priority   cost_rate={m_q2:.3f} ± {s_q2:.3f}")

    print("\nREINFORCE config:")
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")
    print(f"  with_baseline: {with_baseline}")

    model, hist = reinforce_train(env_fn, cfg, env_cfg=env_cfg, out_dir=out_dir,
                                   with_baseline=with_baseline)

    results = {
        "config_name": label,
        "algo": "reinforce" if with_baseline else "reinforce_nobaseline",
        "with_baseline": with_baseline,
        "reinforce_config": asdict(cfg),
        "env_config": env_cfg,
        "baselines": baselines_dict,
        "hist": hist,
    }

    torch.save(model.state_dict(), out_dir / "model_final.pt")
    with open(out_dir / "hist.pkl", "wb") as f:
        pickle.dump(hist, f)
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_dir}")
    return results


def _add_reinforce_cli_flags(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(ReinforceConfig):
        flag = "--" + f.name.replace("_", "-")
        parser.add_argument(flag, dest=f.name, type=type(f.default),
                            default=None,
                            help=f"ReinforceConfig.{f.name} (default {f.default})")


def _build_reinforce_config_from_args(args) -> "ReinforceConfig":
    cfg_dict = {}
    if args.reinforce_cfg_yaml:
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "PyYAML is required to load --reinforce-cfg-yaml. "
                "Install with `pip install pyyaml`."
            ) from e
        cfg_dict.update(yaml.safe_load(Path(args.reinforce_cfg_yaml).read_text()) or {})
    for f in dataclasses.fields(ReinforceConfig):
        v = getattr(args, f.name, None)
        if v is not None:
            cfg_dict[f.name] = v
    return ReinforceConfig(**cfg_dict)


def main(*, with_baseline: bool = True):
    parser = argparse.ArgumentParser(
        description="REINFORCE trainer for the CS2 two-queue two-server N-Model.",
    )
    parser.add_argument("--env-cfg-yaml", type=str, required=True,
                        help="Path to a YAML/JSON file describing the env. "
                             "See paper_experiments/configs/networks/cs2_*.yaml.")
    parser.add_argument("--reinforce-cfg-yaml", type=str, default=None,
                        help="Optional YAML file with ReinforceConfig overrides. "
                             "Individual --<field> flags take precedence.")
    parser.add_argument("--label", type=str,
                        default="reinforce_baseline" if with_baseline else "reinforce_nobaseline",
                        help="Subdirectory label under --outdir.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Base output directory. Default: "
                             "<OR_BENCH_OUTPUT_ROOT or ./runs>/cs2.")
    _add_reinforce_cli_flags(parser)
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else (
        Path(os.environ.get("OR_BENCH_OUTPUT_ROOT", "./runs")).expanduser().resolve() / "cs2"
    )

    env_config = _load_env_cfg(args.env_cfg_yaml)
    print(f"Environment: {args.env_cfg_yaml}  K1={env_config['K1']}  K2={env_config['K2']}  "
          f"T={env_config['horizon_T']}  preemptive={env_config.get('preemptive', True)}")

    cfg = _build_reinforce_config_from_args(args)
    out_dir = outdir / args.label
    run_experiment(args.label, cfg, out_dir, env_config=env_config,
                   with_baseline=with_baseline)


if __name__ == "__main__":
    main()
