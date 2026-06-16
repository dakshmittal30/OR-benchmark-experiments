"""Baseline scheduling policies for the CS2 N-Model.

Six baselines, all evaluated alongside every PPO/REINFORCE run and recorded
under the ``"baselines"`` key of ``results.json``:

- ``policy_random``            , uniform-random over the non-empty queues.
- ``policy_q1_priority``       , always serve class 1 if possible (action 0).
- ``policy_q2_priority``       , always serve class 2 if possible (action 1).
- ``make_affine_threshold_policy(a, b)``     , serve q2 iff ``q2 >= a*q1 + b``.
- ``make_q1_threshold_policy(threshold)``    , serve q1 iff ``q1 > threshold``
                                               (Dai & Gluzman 2021 DP-style).
- ``make_normalized_threshold_policy(a, b)`` , serve q2 iff ``q2/K2 >= a*(q1/K1) + b``.

Every policy returns an int in ``{0, 1}`` (0 = serve q1 on s2, 1 = serve q2
on s2). The "always serve q2 on s2 by default" tie-breaker on empty-empty
states matches the original CS2 trainer.
"""

from __future__ import annotations

import numpy as np


def policy_random(env, obs):
    q1, q2 = map(int, obs[:2])
    feasible = []
    if q1 > 0:
        feasible.append(0)
    if q2 > 0:
        feasible.append(1)
    if not feasible:
        return 0
    return int(np.random.choice(feasible))


def policy_q1_priority(env, obs):
    q1, q2 = map(int, obs[:2])
    if q1 > 0:
        return 0
    return 1


def policy_q2_priority(env, obs):
    q1, q2 = map(int, obs[:2])
    if q2 > 0:
        return 1
    return 0


def make_affine_threshold_policy(a: float = 1.0, b: float = 0.0):
    """Serve q2 on Server 2 iff ``q2 >= a*q1 + b``."""

    def pi(env, obs):
        q1, q2 = map(int, obs[:2])
        if q1 == 0 and q2 == 0:
            return 0
        if q1 == 0:
            return 1
        if q2 == 0:
            return 0
        return 1 if q2 >= a * q1 + b else 0

    return pi


def make_q1_threshold_policy(threshold: int = 2):
    """DP-style threshold: serve q1 iff ``q1 > threshold``, else serve q2.
    Matches Dai & Gluzman 2021.
    """

    def pi(env, obs):
        q1, q2 = map(int, obs[:2])
        if q1 == 0 and q2 == 0:
            return 0
        if q1 == 0:
            return 1
        if q2 == 0:
            return 0
        return 0 if q1 > threshold else 1

    return pi


def make_normalized_threshold_policy(a: float = 1.0, b: float = 0.0):
    """Serve q2 on Server 2 iff ``q2/K2 >= a*(q1/K1) + b``."""

    def pi(env, obs):
        q1, q2 = map(int, obs[:2])
        if q1 == 0 and q2 == 0:
            return 0
        if q1 == 0:
            return 1
        if q2 == 0:
            return 0
        lhs = q2 / max(env.K2, 1)
        rhs = a * (q1 / max(env.K1, 1)) + b
        return 1 if lhs >= rhs else 0

    return pi


__all__ = [
    "policy_random",
    "policy_q1_priority",
    "policy_q2_priority",
    "make_affine_threshold_policy",
    "make_q1_threshold_policy",
    "make_normalized_threshold_policy",
]
