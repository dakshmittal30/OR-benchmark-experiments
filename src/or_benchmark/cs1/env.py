"""Two-class single-server queue environment with state-dependent slowdown.

This is the simulator for CS1. The same class supports two variants of the
*Restricting the policy class* experiment via the ``work_conservation`` flag:

- ``work_conservation=True`` (default, classical) — if the policy picks an
  infeasible action (e.g. serve queue 1 when ``q_1 == 0``) the env *substitutes*
  the first valid action. The server never idles when work exists.
- ``work_conservation=False`` — an infeasible action is treated as IDLE.
  The server "sits the event out" and the holding cost accrues. Used for the
  paper's masking-vs-no-masking ablation.

Service is non-preemptive: once a class starts being served, the sampled
service time runs to completion.
"""

from __future__ import annotations

import numpy as np


class TwoClassAsymmetricSlowdownEnv:
    """
    Two-class queueing env with asymmetric slowdown.

    Uses separate RNGs for arrivals vs service times so that the same seed
    produces the identical arrival sequence regardless of the policy's actions.
    Only service times (which depend on the action) use a separate RNG stream.

    Seed layout:
        arrival RNG  = seed
        service RNG  = seed + 1_000_000
    """
    def __init__(self, cfg: dict, seed=0, init_q=(0, 0)):
        # If cfg sets "work_conservation": False, infeasible actions become idle
        # instead of being substituted. Default is the classical behaviour.
        self.work_conservation = bool(cfg.get("work_conservation", True))
        self.lambdas = np.array(cfg["lambdas"], dtype=float)
        self.muN = np.array(cfg["mu_normal"], dtype=float)
        self.h = np.array(cfg["holding_costs"], dtype=float)
        self.T = float(cfg["horizon_T"])
        self.k1 = int(cfg["k1"])
        self.k2 = int(cfg["k2"])
        self.beta = np.array(cfg["beta"], dtype=float)
        # Queue capacity: arrivals beyond this are rejected (lost)
        q_cap = cfg.get("queue_capacity", 100)
        self.queue_capacity = np.array([q_cap, q_cap], dtype=np.int64)
        self.init_q = np.array(init_q, dtype=np.int64)
        self._base_seed = seed
        self.idle_action = 2
        self.action_dim = 3
        self.t = 0.0
        self.q = np.zeros(2, dtype=np.int64)
        self.next_arrival = np.zeros(2, dtype=float)
        self.done = False
        self.total_cost = 0.0
        self.q1_slow_time = 0.0
        self.q2_slow_time = 0.0
        self.both_slow_time = 0.0
        # Pre-generated arrival times (filled at reset)
        self._arrivals = [[], []]  # list of absolute arrival times per class
        self._arr_idx = [0, 0]     # pointer into each arrival list
        # Separate RNG for service times only
        self.rng_service = np.random.default_rng(seed + 1_000_000)

    def _pregenerate_arrivals(self, rng):
        """Pre-generate all arrival times up to horizon T for both classes."""
        for i in range(2):
            times = []
            t = rng.exponential(1.0 / self.lambdas[i])
            while t < self.T:
                times.append(t)
                t += rng.exponential(1.0 / self.lambdas[i])
            self._arrivals[i] = times
            self._arr_idx[i] = 0

    def _peek_next_arrival(self, cls):
        """Return the next arrival time for class cls, or inf if none left."""
        idx = self._arr_idx[cls]
        if idx < len(self._arrivals[cls]):
            return self._arrivals[cls][idx]
        return float("inf")

    def _pop_arrival(self, cls):
        """Consume and return the next arrival time for class cls."""
        t = self._arrivals[cls][self._arr_idx[cls]]
        self._arr_idx[cls] += 1
        return t

    def reset(self, seed=None):
        if seed is not None:
            self._base_seed = seed
        self.t = 0.0
        self.q[:] = self.init_q
        self.done = False
        self.total_cost = 0.0
        self.q1_slow_time = 0.0
        self.q2_slow_time = 0.0
        self.both_slow_time = 0.0
        # Arrivals: deterministic given seed, independent of policy
        rng_arr = np.random.default_rng(self._base_seed)
        self._pregenerate_arrivals(rng_arr)
        # Set next_arrival pointers for step() logic
        self.next_arrival[0] = self._peek_next_arrival(0)
        self.next_arrival[1] = self._peek_next_arrival(1)
        # Service RNG: separate stream
        self.rng_service = np.random.default_rng(self._base_seed + 1_000_000)
        return self.q.copy()

    def q1_slow_active(self):
        return int(self.q[0] >= self.k1)

    def q2_slow_active(self):
        return int(self.q[1] >= self.k2)

    def holding_cost_rate(self):
        return float(np.dot(self.h, self.q))

    def _advance_time(self, t_new):
        dt = t_new - self.t
        if dt < 0:
            raise RuntimeError("Time went backwards.")
        self.total_cost += dt * self.holding_cost_rate()
        q1slow = self.q1_slow_active()
        q2slow = self.q2_slow_active()
        if q1slow:
            self.q1_slow_time += dt
        if q2slow:
            self.q2_slow_time += dt
        if q1slow and q2slow:
            self.both_slow_time += dt
        self.t = t_new
        return dt

    def mu_effective_given_state(self, cls, q_state):
        if cls == 0:
            if q_state[0] >= self.k1:
                return max(float(self.beta[0] * self.muN[0]), 1e-6)
            return max(float(self.muN[0]), 1e-6)
        elif cls == 1:
            if q_state[1] >= self.k2:
                return max(float(self.beta[1] * self.muN[1]), 1e-6)
            return max(float(self.muN[1]), 1e-6)
        else:
            raise ValueError("cls must be 0 or 1")

    def valid_action_mask(self):
        mask = np.zeros(self.action_dim, dtype=np.float32)
        if self.q.sum() == 0:
            mask[self.idle_action] = 1.0
        else:
            mask[0] = 1.0 if self.q[0] > 0 else 0.0
            mask[1] = 1.0 if self.q[1] > 0 else 0.0
        return mask

    def _consume_next_arrival(self, j):
        """Pop arrival for class j and update next_arrival pointer."""
        self._pop_arrival(j)
        self.next_arrival[j] = self._peek_next_arrival(j)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode done. Call reset().")
        mask = self.valid_action_mask()
        if mask[action] < 0.5:
            if self.work_conservation:
                # Work-conserving fallback: substitute the first valid action.
                action = int(np.flatnonzero(mask > 0.5)[0])
            else:
                # No-work-conservation: any infeasible choice (including
                # explicit idle when work exists) is treated as IDLE.
                action = self.idle_action
        cost_before = self.total_cost
        t_before = self.t

        if action == self.idle_action:
            j = int(np.argmin(self.next_arrival))
            t_arr = float(self.next_arrival[j])
            if t_arr >= self.T:
                self._advance_time(self.T)
                self.done = True
                return self.q.copy(), -(self.total_cost - cost_before), True, {"dt": self.t - t_before}
            self._advance_time(t_arr)
            if self.q[j] < self.queue_capacity[j]:
                self.q[j] += 1
            self._consume_next_arrival(j)
            return self.q.copy(), -(self.total_cost - cost_before), False, {"dt": self.t - t_before}

        cls = int(action)
        q_at_service_start = self.q.copy()
        mu = self.mu_effective_given_state(cls, q_at_service_start)
        self.q[cls] -= 1
        service_time = float(self.rng_service.exponential(1.0 / mu))
        t_completion = self.t + service_time

        while True:
            j = int(np.argmin(self.next_arrival))
            t_next_arr = float(self.next_arrival[j])
            if t_next_arr < t_completion and t_next_arr < self.T:
                self._advance_time(t_next_arr)
                if self.q[j] < self.queue_capacity[j]:
                    self.q[j] += 1
                self._consume_next_arrival(j)
                continue
            t_end = min(t_completion, self.T)
            self._advance_time(t_end)
            if t_end >= self.T:
                self.done = True
                return self.q.copy(), -(self.total_cost - cost_before), True, {"dt": self.t - t_before}
            break

        return self.q.copy(), -(self.total_cost - cost_before), False, {"dt": self.t - t_before}


# ============================================================
# Policies
# ============================================================
