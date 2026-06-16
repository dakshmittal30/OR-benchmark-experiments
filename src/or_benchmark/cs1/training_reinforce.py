"""REINFORCE trainer + experiment driver for CS1.

The trainer (:func:`reinforce_train`) and the experiment driver
(:func:`run_experiment`) accept a ``with_baseline`` keyword. The two thin
shims in this package , ``experiment_reinforce_baseline.py`` and
``experiment_reinforce_nobaseline.py`` , set that flag accordingly and
dispatch into :func:`main`.

The two variants differ in exactly one block of the policy update:

- ``with_baseline=True``  , subtract the batch mean from the per-step
  reward-to-go and normalise by the batch std before applying the
  log-likelihood weight. Standard variance-reduction trick.
- ``with_baseline=False`` , use the raw reward-to-go. Textbook vanilla
  REINFORCE with only the (unbiased) reward-to-go variance trick.

Both variants are mask-aware: at sampling time the policy never picks an
infeasible action (so the env's silent feasibility fallback can't bias
credit assignment). They reuse the env, baseline policies, evaluation
helper, and policy network from the parent :mod:`or_benchmark.cs1` package.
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
import torch.optim as optim

from .env import TwoClassAsymmetricSlowdownEnv
from .policy import PolicyNet, obs_encode, mask_logits as _mask_logits
from .baselines import policy_random, make_static_cmu_policy, make_reverse_cmu_policy
from .evaluation import evaluate
from .helper import _load_env_cfg


# Match the eval-seed convention used by training_ppo so the random/c𝜇
# baseline numbers are directly comparable to PPO's results.json output.
EVAL_SEED = 500_000


@dataclasses.dataclass
class ReinforceConfig:
    seed: int = 0
    total_updates: int = 300
    batch_episodes: int = 20
    lr: float = 3e-4
    hidden: int = 64
    activation: str = "relu"      # ReLU matches the paper's REINFORCE network
    gamma: float = 1.0
    obs_scale: float = 20.0
    max_grad_norm: float = 1.0
    eval_every: int = 10
    eval_episodes: int = 200


def _rollout_episode(env_fn, model, cfg, seed, *, mask_logits_fn):
    """Mask-aware rollout: mask logits with ``env.valid_action_mask()`` before
    sampling so the policy never picks an infeasible action.
    """
    env = env_fn(seed)
    q = env.reset(seed)
    obs_buf, act_buf, mask_buf, rew_buf = [], [], [], []
    while not env.done:
        obs = obs_encode(q, cfg.obs_scale)
        mask = env.valid_action_mask()
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs_t)
            logits = mask_logits_fn(logits, mask_t)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
        obs_buf.append(obs)
        act_buf.append(int(a.item()))
        mask_buf.append(mask.astype(np.float32))
        q, r, done, _ = env.step(int(a.item()))
        rew_buf.append(float(r))
    return (np.array(obs_buf, dtype=np.float32),
            np.array(act_buf, dtype=np.int64),
            np.array(mask_buf, dtype=np.float32),
            np.array(rew_buf, dtype=np.float32))


def reinforce_train(env_fn, cfg: "ReinforceConfig", env_cfg=None, out_dir=None, *,
                    with_baseline: bool = True):
    if env_cfg is None:
        raise ValueError(
            "reinforce_train requires env_cfg. The library does not ship "
            "default env configurations; pass an env_cfg dict (see "
            "paper_experiments/configs/networks/*.yaml for canonical examples)."
        )
    mask_logits_fn = partial(_mask_logits, work_conservation=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.set_num_threads(1)

    model = PolicyNet(hidden=cfg.hidden, activation=cfg.activation)
    opt = optim.Adam(model.parameters(), lr=cfg.lr)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    hist = {
        "update_idx": [], "train_cost_rate": [],
        "eval_update_idx": [], "eval_cost_rate": [], "eval_cost_std": [],
    }

    def greedy_policy(env, q):
        obs_t = torch.tensor(obs_encode(q, cfg.obs_scale), dtype=torch.float32).unsqueeze(0)
        mask_t = torch.tensor(env.valid_action_mask(), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs_t)
            logits = mask_logits_fn(logits, mask_t)
            return int(torch.argmax(torch.softmax(logits, dim=-1), dim=-1).item())

    tag = "with_baseline" if with_baseline else "no_baseline"

    m0, s0, *_ = evaluate(env_fn, greedy_policy,
                           episodes=cfg.eval_episodes, seed=EVAL_SEED)
    hist["eval_update_idx"].append(0)
    hist["eval_cost_rate"].append(m0)
    hist["eval_cost_std"].append(s0)
    print(f"[reinforce/{tag} @ 0] eval={m0:.3f} ± {s0:.3f}")

    ep_seed = cfg.seed * 1_000
    t0 = time.time()
    for u in range(1, cfg.total_updates + 1):
        all_obs, all_act, all_mask, all_ret = [], [], [], []
        ep_cost_rates = []
        for _ in range(cfg.batch_episodes):
            ep_seed += 1
            obs, act, mask, rew = _rollout_episode(
                env_fn, model, cfg, ep_seed, mask_logits_fn=mask_logits_fn,
            )
            if len(rew) == 0:
                continue
            T = len(rew)
            returns = np.zeros_like(rew)
            running = 0.0
            for t in range(T - 1, -1, -1):
                running = rew[t] + cfg.gamma * running
                returns[t] = running
            all_obs.append(obs)
            all_act.append(act)
            all_mask.append(mask)
            all_ret.append(returns)
            ep_cost_rates.append(float(-np.sum(rew) / env_cfg["horizon_T"]))

        obs_t = torch.tensor(np.concatenate(all_obs, axis=0), dtype=torch.float32)
        act_t = torch.tensor(np.concatenate(all_act, axis=0), dtype=torch.long)
        mask_t = torch.tensor(np.concatenate(all_mask, axis=0), dtype=torch.float32)
        ret_arr = np.concatenate(all_ret, axis=0)

        # The ONLY block that differs between the two variants.
        if with_baseline:
            adv_arr = ret_arr - ret_arr.mean()
            if adv_arr.std() > 1e-6:
                adv_arr = adv_arr / (adv_arr.std() + 1e-6)
            weight_t = torch.tensor(adv_arr, dtype=torch.float32)
        else:
            weight_t = torch.tensor(ret_arr, dtype=torch.float32)

        logits, _ = model(obs_t)
        logits = mask_logits_fn(logits, mask_t)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(act_t)
        loss = -(logp * weight_t).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()

        hist["update_idx"].append(u)
        hist["train_cost_rate"].append(float(np.mean(ep_cost_rates)))

        if u % cfg.eval_every == 0 or u == cfg.total_updates:
            m, s, *_ = evaluate(env_fn, greedy_policy,
                                 episodes=cfg.eval_episodes, seed=EVAL_SEED)
            hist["eval_update_idx"].append(u)
            hist["eval_cost_rate"].append(m)
            hist["eval_cost_std"].append(s)
            elapsed = time.time() - t0
            eta = (elapsed / u) * (cfg.total_updates - u)
            print(f"[reinforce/{tag} @ {u:3d}] train={np.mean(ep_cost_rates):.2f}  "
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
        return TwoClassAsymmetricSlowdownEnv(env_cfg, seed=seed, init_q=(0, 0))

    pi_cmu = make_static_cmu_policy(env_cfg["holding_costs"], env_cfg["mu_normal"])
    pi_rev_cmu = make_reverse_cmu_policy(env_cfg["holding_costs"], env_cfg["mu_normal"])

    n_eval = cfg.eval_episodes
    m_r, s_r, *_ = evaluate(env_fn, policy_random, episodes=n_eval, seed=EVAL_SEED)
    m_c, s_c, *_ = evaluate(env_fn, pi_cmu, episodes=n_eval, seed=EVAL_SEED)
    m_rc, s_rc, *_ = evaluate(env_fn, pi_rev_cmu, episodes=n_eval, seed=EVAL_SEED)
    baselines_dict = {
        "random":  {"cost_rate": m_r,  "std": s_r},
        "cmu":     {"cost_rate": m_c,  "std": s_c},
        "rev_cmu": {"cost_rate": m_rc, "std": s_rc},
    }
    print(f"Random        cost_rate={m_r:.3f} ± {s_r:.3f}")
    print(f"Static c*mu   cost_rate={m_c:.3f} ± {s_c:.3f}")
    print(f"Reverse c*mu  cost_rate={m_rc:.3f} ± {s_rc:.3f}")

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
    """Add one CLI flag per :class:`ReinforceConfig` field for individual
    overrides. Defaults come from the dataclass field defaults."""
    for f in dataclasses.fields(ReinforceConfig):
        flag = "--" + f.name.replace("_", "-")
        parser.add_argument(flag, dest=f.name, type=type(f.default),
                            default=None,
                            help=f"ReinforceConfig.{f.name} (default {f.default})")


def _build_reinforce_config_from_args(args) -> "ReinforceConfig":
    """Construct a :class:`ReinforceConfig` from CLI overrides, optionally
    seeded by a YAML file."""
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
        description="REINFORCE trainer for the CS1 two-class single-server queue.",
    )
    parser.add_argument("--env-cfg-yaml", type=str, required=True,
                        help="Path to a YAML/JSON file describing the env "
                             "(lambdas, mu_normal, holding_costs, horizon_T, "
                             "k1, k2, beta, queue_capacity). See "
                             "paper_experiments/configs/networks/*.yaml.")
    parser.add_argument("--reinforce-cfg-yaml", type=str, default=None,
                        help="Optional YAML file with ReinforceConfig overrides. "
                             "Individual --<field> flags take precedence.")
    parser.add_argument("--label", type=str,
                        default="reinforce_baseline" if with_baseline else "reinforce_nobaseline",
                        help="Subdirectory label under --outdir.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Base output directory. Default: "
                             "<OR_BENCH_OUTPUT_ROOT or ./runs>/cs1. Pass an "
                             "explicit path to override the env var.")
    _add_reinforce_cli_flags(parser)
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else (
        Path(os.environ.get("OR_BENCH_OUTPUT_ROOT", "./runs")).expanduser().resolve() / "cs1"
    )

    env_config = _load_env_cfg(args.env_cfg_yaml)
    print(f"Environment: {args.env_cfg_yaml}  k1={env_config['k1']}  k2={env_config['k2']}  "
          f"cap={env_config.get('queue_capacity', 100)}")

    cfg = _build_reinforce_config_from_args(args)
    out_dir = outdir / args.label
    run_experiment(args.label, cfg, out_dir, env_config=env_config,
                   with_baseline=with_baseline)


if __name__ == "__main__":
    main()
