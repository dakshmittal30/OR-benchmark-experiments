"""Two-queue, two-server N-Model environment with finite horizon, finite
capacity, optional preemption, and piecewise-constant non-stationary
arrival/service rates.

Topology (Harrison 1998):
- Two job classes (queue 1, queue 2). Server 1 is dedicated to queue 1.
- Server 2 is flexible: it can serve either class.
- The agent controls Server 2 only. Server 1 routes automatically whenever
  it's idle and a class-1 job is waiting.
- State: ``(q1, q2)`` total jobs in system (including in service); the obs
  may additionally include normalised time ``t/T`` when
  ``use_time_in_state=True``.
- Action: ``0`` = assign Server 2 to class 1, ``1`` = assign Server 2 to
  class 2.

Two flags in ``cfg`` control behaviour:

- ``preemptive`` (env-level)
  - ``True``  , decisions at every event; server 2 may preempt mid-service
    if the policy's chosen action changes (memoryless exponential service).
  - ``False`` , server 2 only re-evaluates when it becomes idle.

- ``work_conservation`` (policy-level , used by the trainer's
  :func:`mask_logits` and by the env's ``_desired_s2_action``)
  - ``True``  , if the agent picks an empty class, server 2 serves the
    other (non-empty) class instead. Cannot waste server time.
  - ``False`` , if the agent picks an empty class, server 2 idles.
    The policy bears the cost of bad action choices directly.

Surge / non-stationarity is purely a property of the ``cfg``:
``arrival_profile`` and ``service_profile`` are lists of
``(start_frac, end_frac, multipliers)``.  A single ``(0.0, 1.0, ones)``
entry gives stationary behaviour.
"""

from __future__ import annotations

import numpy as np


class TwoQueueTwoServerNEnv:
    """
    Two-queue, two-server N-Model with finite capacity, finite horizon and
    optional preemption / non-stationarity.

    cfg keys (the env's contract):
    - ``lambdas`` , length-2 list of base arrival rates.
    - ``service_rates`` , length-3 list ``(mu11, mu21, mu22)``.
    - ``holding_costs`` , length-2 list ``(h1, h2)``.
    - ``horizon_T`` , episode horizon (float).
    - ``K1, K2`` , per-queue buffer capacities (ints).
    - ``preemptive`` , bool (env-level; see module docstring).
    - ``work_conservation`` , bool (policy-level; see module docstring).
    - ``use_time_in_state`` , bool. If True, observation is ``[q1, q2, t/T]``.
    - ``arrival_profile`` , list of ``(start_frac, end_frac, (m1, m2))``.
    - ``service_profile`` , list of ``(start_frac, end_frac, (m11, m21, m22))``.
    """

    def __init__(self, cfg: dict, seed: int = 0, init_q=(0, 0)):
        self.base_lambdas = np.array(cfg["lambdas"], dtype=float)
        self.base_mus = np.array(cfg["service_rates"], dtype=float)
        self.h = np.array(cfg["holding_costs"], dtype=float)
        self.T = float(cfg["horizon_T"])
        self.K1 = int(cfg["K1"])
        self.K2 = int(cfg["K2"])
        self.init_q = np.array(init_q, dtype=np.int64)

        self.use_time_in_state = bool(cfg.get("use_time_in_state", True))
        self.preemptive = bool(cfg.get("preemptive", True))
        self.work_conservation = bool(cfg.get("work_conservation", True))
        self.arrival_profile = cfg.get("arrival_profile", [(0.0, 1.0, (1.0, 1.0))])
        self.service_profile = cfg.get("service_profile", [(0.0, 1.0, (1.0, 1.0, 1.0))])
        self.arrival_intervals = self._build_arrival_intervals()
        self.service_intervals = self._build_service_intervals()

        self._base_seed = seed
        self.action_dim = 2

        self.t = 0.0
        self.q = np.zeros(2, dtype=np.int64)
        self.done = False
        self.total_cost = 0.0
        self.blocked = np.zeros(2, dtype=np.int64)
        self.arrivals = np.zeros(2, dtype=np.int64)

        # Server state
        self.s1_busy = False
        self.s2_busy = False
        self.s1_cls = None
        self.s2_cls = None
        self.t_comp1 = float("inf")
        self.t_comp2 = float("inf")

        # Pre-generated arrival times
        self._arrivals = [[], []]
        self._arr_idx = [0, 0]
        self.next_arrival = np.zeros(2, dtype=float)

        # Separate service RNG so same seed gives identical arrivals across policies
        self.rng_service = np.random.default_rng(seed + 1_000_000)

    # ─── profile / rate helpers ──────────────────────────────────────────

    def _build_arrival_intervals(self):
        intervals = []
        for start_frac, end_frac, mults in self.arrival_profile:
            start_frac = float(start_frac)
            end_frac = float(end_frac)
            mults = np.asarray(mults, dtype=float)
            if mults.shape != (2,):
                raise ValueError("Each arrival_profile entry must contain two multipliers.")
            if not (0.0 <= start_frac <= 1.0 and 0.0 <= end_frac <= 1.0):
                raise ValueError("arrival_profile fractions must lie in [0, 1].")
            if end_frac < start_frac:
                raise ValueError("arrival_profile requires end_frac >= start_frac.")
            t0 = start_frac * self.T
            t1 = end_frac * self.T
            lams = self.base_lambdas * mults
            intervals.append((t0, t1, lams))
        intervals.sort(key=lambda x: x[0])
        return intervals

    def _build_service_intervals(self):
        intervals = []
        for start_frac, end_frac, mults in self.service_profile:
            start_frac = float(start_frac)
            end_frac = float(end_frac)
            mults = np.asarray(mults, dtype=float)
            if mults.shape != (3,):
                raise ValueError("Each service_profile entry must contain three multipliers.")
            if not (0.0 <= start_frac <= 1.0 and 0.0 <= end_frac <= 1.0):
                raise ValueError("service_profile fractions must lie in [0, 1].")
            if end_frac < start_frac:
                raise ValueError("service_profile requires end_frac >= start_frac.")
            t0 = start_frac * self.T
            t1 = end_frac * self.T
            mus = self.base_mus * mults
            intervals.append((t0, t1, mus))
        intervals.sort(key=lambda x: x[0])
        return intervals

    def _get_service_rates_at(self, t):
        for t0, t1, mus in self.service_intervals:
            if t0 <= t < t1:
                return mus
        return self.base_mus

    def _pregenerate_arrivals(self, rng):
        self._arrivals = [[], []]
        self._arr_idx = [0, 0]
        for cls in range(2):
            times = []
            for t0, t1, lams in self.arrival_intervals:
                lam = float(lams[cls])
                if lam <= 0 or t1 <= t0:
                    continue
                t = t0 + float(rng.exponential(1.0 / lam))
                while t < t1:
                    times.append(t)
                    t += float(rng.exponential(1.0 / lam))
            times.sort()
            self._arrivals[cls] = times

    def _peek_next_arrival(self, cls):
        idx = self._arr_idx[cls]
        if idx < len(self._arrivals[cls]):
            return self._arrivals[cls][idx]
        return float("inf")

    def _consume_next_arrival(self, cls):
        self._arr_idx[cls] += 1
        self.next_arrival[cls] = self._peek_next_arrival(cls)

    # ─── observation / cost ──────────────────────────────────────────────

    def _obs(self):
        if self.use_time_in_state:
            tau = self.t / self.T if self.T > 0 else 0.0
            return np.array([self.q[0], self.q[1], tau], dtype=np.float32)
        return self.q.astype(np.float32).copy()

    def holding_cost_rate(self):
        return float(np.dot(self.h, self.q))

    def _advance_time(self, t_new):
        dt = t_new - self.t
        if dt < -1e-12:
            raise RuntimeError("Time went backwards.")
        dt = max(dt, 0.0)
        self.total_cost += dt * self.holding_cost_rate()
        self.t = t_new
        return dt

    # ─── service / routing ───────────────────────────────────────────────

    def _start_service_s1(self):
        """Server 1 is dedicated to Q1, automatic routing."""
        if self.s1_busy or self.q[0] <= 0:
            return
        self.s1_busy = True
        self.s1_cls = 0
        mu11 = float(self._get_service_rates_at(self.t)[0])
        if mu11 <= 0:
            raise RuntimeError("Invalid service rate for server 1 (mu11 <= 0).")
        self.t_comp1 = self.t + float(self.rng_service.exponential(1.0 / mu11))

    def _avail_for_s2(self):
        """Jobs available for server 2 to serve (not being served by server 1)."""
        a0 = self.q[0] - (1 if self.s1_busy else 0)
        a1 = self.q[1]
        return max(a0, 0), max(a1, 0)

    def _start_service_s2(self, cls):
        if self.s2_busy:
            raise RuntimeError("Server 2 already busy.")
        avail0, avail1 = self._avail_for_s2()
        if cls == 0 and avail0 <= 0:
            raise RuntimeError("No class-1 job available for server 2.")
        if cls == 1 and avail1 <= 0:
            raise RuntimeError("No class-2 job available for server 2.")
        self.s2_busy = True
        self.s2_cls = cls
        mus = self._get_service_rates_at(self.t)
        mu = float(mus[1] if cls == 0 else mus[2])
        if mu <= 0:
            raise RuntimeError(f"Invalid service rate for server 2 class {cls + 1} (mu <= 0).")
        self.t_comp2 = self.t + float(self.rng_service.exponential(1.0 / mu))

    def _route_server1_if_possible(self):
        """Server 1 auto-pulls from Q1 if idle and a waiting class-1 job exists.

        Hand-off (preemptive only): if s1 is idle and s2 is serving class 1,
        preempt s2 so s1 (the faster server for class 1) takes over.
        Memoryless service makes the restart statistically equivalent.
        """
        if self.s1_busy:
            return
        if self.preemptive and self.s2_busy and self.s2_cls == 0:
            self.s2_busy = False
            self.s2_cls = None
            self.t_comp2 = float("inf")
        waiting_0 = self.q[0] - (1 if (self.s2_busy and self.s2_cls == 0) else 0)
        if waiting_0 > 0:
            self._start_service_s1()

    def _admit_arrival(self, cls):
        self.arrivals[cls] += 1
        if cls == 0:
            if self.q[0] >= self.K1:
                self.blocked[0] += 1
            else:
                self.q[0] += 1
        else:
            if self.q[1] >= self.K2:
                self.blocked[1] += 1
            else:
                self.q[1] += 1

    def valid_action_mask(self):
        if not self.preemptive and self.s2_busy:
            raise RuntimeError("valid_action_mask called while Server 2 is busy.")
        avail0, avail1 = self._avail_for_s2()
        mask = np.zeros(self.action_dim, dtype=np.float32)
        if avail0 > 0:
            mask[0] = 1.0
        if avail1 > 0:
            mask[1] = 1.0
        return mask

    def _desired_s2_action(self, agent_action):
        """Compute the actual class server 2 will start serving.

        Behaviour depends on ``cfg["work_conservation"]``:

        - ``True`` (default): if the agent picks an empty class, fall back to
          the non-empty one (server 2 never wastes time).
        - ``False``: if the agent picks an empty class, server 2 idles
          (returns None). The policy bears the cost of bad choices.
        """
        avail0, avail1 = self._avail_for_s2()
        if avail0 <= 0 and avail1 <= 0:
            return None
        if self.work_conservation:
            if avail0 > 0 and avail1 <= 0:
                return 0
            if avail0 <= 0 and avail1 > 0:
                return 1
            return agent_action if agent_action in (0, 1) else 0
        if agent_action == 0:
            return 0 if avail0 > 0 else None
        if agent_action == 1:
            return 1 if avail1 > 0 else None
        return None

    # ─── lifecycle ───────────────────────────────────────────────────────

    def reset(self, seed=None):
        if seed is not None:
            self._base_seed = seed
        self.t = 0.0
        self.q[:] = self.init_q
        self.done = False
        self.total_cost = 0.0
        self.blocked[:] = 0
        self.arrivals[:] = 0
        self.s1_busy = False
        self.s2_busy = False
        self.s1_cls = None
        self.s2_cls = None
        self.t_comp1 = float("inf")
        self.t_comp2 = float("inf")

        rng_arr = np.random.default_rng(self._base_seed)
        self._pregenerate_arrivals(rng_arr)
        self.next_arrival[0] = self._peek_next_arrival(0)
        self.next_arrival[1] = self._peek_next_arrival(1)
        self.rng_service = np.random.default_rng(self._base_seed + 1_000_000)
        self._route_server1_if_possible()
        return self._obs()

    def _process_event(self):
        if abs(self.t - self.t_comp1) < 1e-12:
            self.q[0] = max(self.q[0] - 1, 0)
            self.s1_busy = False
            self.s1_cls = None
            self.t_comp1 = float("inf")
        if abs(self.t - self.t_comp2) < 1e-12:
            self.q[self.s2_cls] = max(self.q[self.s2_cls] - 1, 0)
            self.s2_busy = False
            self.s2_cls = None
            self.t_comp2 = float("inf")
        for cls in range(2):
            if abs(self.t - self.next_arrival[cls]) < 1e-12:
                self._admit_arrival(cls)
                self._consume_next_arrival(cls)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode done. Call reset().")
        if not self.preemptive and self.s2_busy:
            raise RuntimeError("step() called while Server 2 is busy.")
        cost_before = self.total_cost
        t_before = self.t
        if self.preemptive:
            return self._step_preemptive(action, cost_before, t_before)
        return self._step_nonpreemptive(action, cost_before, t_before)

    def _step_preemptive(self, action, cost_before, t_before):
        desired = self._desired_s2_action(action)
        if not self.s2_busy:
            if desired is not None:
                self._start_service_s2(desired)
        else:
            if desired is not None and desired != self.s2_cls:
                self.s2_busy = False
                self.s2_cls = None
                self.t_comp2 = float("inf")
                self._start_service_s2(desired)
        self._route_server1_if_possible()
        t_next = min(self.next_arrival[0], self.next_arrival[1],
                     self.t_comp1, self.t_comp2, self.T)
        self._advance_time(t_next)
        if self.t >= self.T:
            self.done = True
            return self._obs(), -(self.total_cost - cost_before), True, {"dt": self.t - t_before}
        self._process_event()
        self._route_server1_if_possible()
        return self._obs(), -(self.total_cost - cost_before), False, {"dt": self.t - t_before}

    def _step_nonpreemptive(self, action, cost_before, t_before):
        desired = self._desired_s2_action(action)
        if desired == 0:
            self._start_service_s2(0)
        elif desired == 1:
            self._start_service_s2(1)
        self._route_server1_if_possible()
        while True:
            t_next = min(self.next_arrival[0], self.next_arrival[1],
                         self.t_comp1, self.t_comp2, self.T)
            self._advance_time(t_next)
            if self.t >= self.T:
                self.done = True
                return self._obs(), -(self.total_cost - cost_before), True, {"dt": self.t - t_before}
            self._process_event()
            self._route_server1_if_possible()
            if not self.s2_busy:
                avail0, avail1 = self._avail_for_s2()
                if avail0 > 0 or avail1 > 0:
                    return self._obs(), -(self.total_cost - cost_before), False, {"dt": self.t - t_before}
