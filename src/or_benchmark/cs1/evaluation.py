"""Policy evaluation + trajectory-simulation helpers for CS1.

Function bodies are byte-identical to the originals in the pre-refactor
``or_benchmark.cs1.train_ppo`` source.
"""

from __future__ import annotations

import numpy as np


def evaluate(env_fn, policy_fn, episodes=200, seed=10_000, gamma=None):
    rates, q1slow_fracs, q2slow_fracs, bothslow_fracs, disc_returns = [], [], [], [], []
    for k in range(episodes):
        env = env_fn(seed + k)
        q = env.reset(seed + k)
        disc_return = 0.0
        gamma_t = 1.0
        while not env.done:
            a = policy_fn(env, q)
            q, r, done, info = env.step(a)
            if gamma is not None:
                disc_return += gamma_t * r
                gamma_t *= gamma
        rates.append(env.total_cost / env.T)
        q1slow_fracs.append(env.q1_slow_time / env.T)
        q2slow_fracs.append(env.q2_slow_time / env.T)
        bothslow_fracs.append(env.both_slow_time / env.T)
        disc_returns.append(disc_return)
    return (
        float(np.mean(rates)), float(np.std(rates)),
        float(np.mean(q1slow_fracs)), float(np.mean(q2slow_fracs)),
        float(np.mean(bothslow_fracs)),
        float(np.mean(disc_returns)) if gamma is not None else None,
    )


def simulate_trajectory(env_fn, policy_fn, seed=99999):
    """Run one episode, recording (time, q1, q2) at every decision epoch."""
    env = env_fn(seed)
    q = env.reset(seed)
    times = [0.0]
    q1s = [int(q[0])]
    q2s = [int(q[1])]
    while not env.done:
        a = policy_fn(env, q)
        q, r, done, info = env.step(a)
        times.append(env.t)
        q1s.append(int(q[0]))
        q2s.append(int(q[1]))
    return np.array(times), np.array(q1s), np.array(q2s)
