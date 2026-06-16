"""Baseline scheduling policies for the CS1 two-class queue.

These are the policies used as baselines in every PPO training run; each run
evaluates them once and writes their cost rate into ``results.json``.

- ``policy_random``           , uniform-random work-conserving sampler.
- ``make_static_cmu_policy``  , the standard c𝜇-rule (serve class with
                                largest ``h_i * mu_i`` whenever both queues
                                are non-empty).
- ``make_reverse_cmu_policy`` , the reverse c𝜇-rule (smallest ``h_i * mu_i``).
                                Used as a sanity check / pessimistic baseline.
"""

from __future__ import annotations

import numpy as np


def policy_random(env, q):
    nonempty = [i for i in range(2) if q[i] > 0]
    if len(nonempty) == 0:
        return env.idle_action
    return int(np.random.choice(nonempty))


def make_static_cmu_policy(holding_costs, mu_normal):
    h = np.array(holding_costs, dtype=float)
    muN = np.array(mu_normal, dtype=float)
    pri = h * muN

    def pi(env, q):
        if q.sum() == 0:
            return env.idle_action
        scores = np.where(q > 0, pri, -1e18)
        return int(np.argmax(scores))
    return pi


def make_reverse_cmu_policy(holding_costs, mu_normal):
    h = np.array(holding_costs, dtype=float)
    muN = np.array(mu_normal, dtype=float)
    pri = h * muN

    def pi(env, q):
        if q.sum() == 0:
            return env.idle_action
        scores = np.where(q > 0, pri, 1e18)
        return int(np.argmin(scores))
    return pi


__all__ = ["policy_random", "make_static_cmu_policy", "make_reverse_cmu_policy"]
