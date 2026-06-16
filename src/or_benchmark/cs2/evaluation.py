"""Policy evaluation + trajectory-simulation helpers for CS2.

Function bodies are byte-identical to the originals in
``or_benchmark.cs2.train_ppo`` (pre-refactor). Only the file boundary and
the module docstring are new.
"""

from __future__ import annotations

import numpy as np


def evaluate(env_fn, policy_fn, episodes=200, seed=10_000, gamma=None):
    rates, totals, blk1, blk2, disc_returns = [], [], [], [] ,[]
    for k in range(episodes):
        env = env_fn(seed + k)
        obs = env.reset(seed + k)
        disc_return = 0.0
        gamma_t = 1.0
        while not env.done:
            a = policy_fn(env, obs)
            obs, r, done, info = env.step(a)
            if gamma is not None:
                disc_return += gamma_t * r
                gamma_t *= gamma

        rates.append(env.total_cost / env.T)
        totals.append(env.total_cost)
        blk1.append(env.blocked[0] / max(env.arrivals[0], 1))
        blk2.append(env.blocked[1] / max(env.arrivals[1], 1))
        disc_returns.append(disc_return)

    return (
        float(np.mean(rates)),
        float(np.std(rates)),
        float(np.mean(totals)),
        float(np.mean(blk1)),
        float(np.mean(blk2)),
        float(np.mean(disc_returns)) if gamma is not None else None,
    )


def simulate_trajectory(env_fn, policy_fn, seed=99999):
    env = env_fn(seed)
    obs = env.reset(seed)
    times = [0.0]
    q1s = [int(obs[0])]
    q2s = [int(obs[1])]

    while not env.done:
        a = policy_fn(env, obs)
        obs, r, done, info = env.step(a)
        times.append(env.t)
        q1s.append(int(obs[0]))
        q2s.append(int(obs[1]))

    return np.array(times), np.array(q1s), np.array(q2s)
