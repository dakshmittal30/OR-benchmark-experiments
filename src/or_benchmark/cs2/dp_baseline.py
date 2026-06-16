"""DP optimum (policy iteration) + MC evaluation for the CS2 N-Model.

Two responsibilities in one file:

1. **DP solver** (originally ``_dp_stationary.py``): exact policy iteration
   on the infinite-horizon average-cost N-Model via uniformisation +
   sparse linear algebra. Optimal policy depends only on the
   ``lambdas``, ``service_rates``, and ``holding_costs`` of the
   *stationary* (non-surge) cfg.

2. **MC evaluation** (originally ``dp_baseline.py``): evaluate the
   DP-derived policy (and reference threshold / priority policies)
   against ``TwoQueueTwoServerNEnv`` under either the stationary regime
   or a surge scenario. Replaces the original hand-written continuous-
   time simulator with the standard env class so DP and PPO see the
   same physics.

The DP solver is preemptive by construction (uniformisation assumes
memoryless service); the MC evaluator can run under either preemptive or
non-preemptive simulation (read from the env_cfg ``preemptive`` flag).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .env import TwoQueueTwoServerNEnv
from .evaluation import evaluate
from .helper import _load_env_cfg


# ============================================================
# DP solver (verbatim from the original _dp_stationary.py).
# Operates on ``lambdas``, ``service_rates`` (mu11, mu21, mu22),
# ``holding_costs`` read from an env_cfg dict.
# ============================================================
# Module-level globals reassigned by _set_globals_from_cfg before each solve.
LAMBDA1 = 0.0
LAMBDA2 = 0.0
MU1 = 0.0
MU2 = 0.0
MU3 = 0.0
H1 = 0.0
H2 = 0.0
B = 0.0


def idx(i: int, j: int, K: int) -> int:
    """Map state (i,j) to a single index."""
    return i * (K + 1) + j


def stage_cost(i: int, j: int) -> float:
    """Holding cost c(x1,x2) = 3*x1 + x2."""
    return H1 * i + H2 * j


def succ_probs(i: int, j: int, a: int, K: int):
    """
    Transition kernel under uniformization for the N-model.

    State:
        (i, j) = (# class-1 jobs, # class-2 jobs)

    Actions:
        a = 1  => class 1 gets preemptive priority on server 2
        a = 2  => class 2 gets preemptive priority on server 2

    Truncation:
        arrivals are clamped at K
    """
    p_up1 = LAMBDA1 / B
    p_up2 = LAMBDA2 / B

    if a == 1:
        # class 1 has priority on server 2
        p_dn1 = (MU1 * (i > 0) + MU2 * (i > 1)) / B
        p_dn2 = (MU3 * ((j > 0) and (i <= 1))) / B
    elif a == 2:
        # class 2 has priority on server 2
        p_dn1 = (MU1 * (i > 0) + MU2 * ((i > 1) and (j == 0))) / B
        p_dn2 = (MU3 * (j > 0)) / B
    else:
        raise ValueError("action must be 1 or 2")

    res = {}

    # arrival of class 1
    ni, nj = min(i + 1, K), j
    res[(ni, nj)] = res.get((ni, nj), 0.0) + p_up1

    # arrival of class 2
    ni, nj = i, min(j + 1, K)
    res[(ni, nj)] = res.get((ni, nj), 0.0) + p_up2

    # departure of class 1
    if p_dn1 > 0:
        ni, nj = max(i - 1, 0), j
        res[(ni, nj)] = res.get((ni, nj), 0.0) + p_dn1

    # departure of class 2
    if p_dn2 > 0:
        ni, nj = i, max(j - 1, 0)
        res[(ni, nj)] = res.get((ni, nj), 0.0) + p_dn2

    # self-transition to make probabilities sum to 1
    res[(i, j)] = res.get((i, j), 0.0) + (1.0 - sum(res.values()))

    return list(res.items())


def policy_eval_sparse(policy: np.ndarray, K: int):
    """
    Evaluate a fixed policy for the average-cost Bellman equations:

        g + h(x) = c(x) + sum_y P(y|x,pi(x)) h(y)

    with reference state h(0,0) = 0.

    Returns:
        h : relative value function, shape (K+1, K+1)
        g : average cost
    """
    n_states = (K + 1) * (K + 1)
    n_unknowns = n_states  # (n_states - 1) values + 1 average cost g
    ref = 0  # reference state = (0,0)

    rows, cols, data = [], [], []
    b = np.zeros(n_unknowns)

    for i in range(K + 1):
        for j in range(K + 1):
            s = idx(i, j, K)
            eq = s
            b[eq] = stage_cost(i, j)

            trans = succ_probs(i, j, int(policy[i, j]), K)

            if s == ref:
                # g - sum_{y != ref} P(y|ref) h(y) = c(ref)
                rows.append(eq)
                cols.append(n_unknowns - 1)
                data.append(1.0)

                for (ni, nj), p in trans:
                    sy = idx(ni, nj, K)
                    if sy == ref:
                        continue
                    rows.append(eq)
                    cols.append(sy - 1)
                    data.append(-p)
            else:
                # h(s) + g - sum_{y != ref} P(y|s) h(y) = c(s)
                rows.append(eq)
                cols.append(s - 1)
                data.append(1.0)

                rows.append(eq)
                cols.append(n_unknowns - 1)
                data.append(1.0)

                for (ni, nj), p in trans:
                    sy = idx(ni, nj, K)
                    if sy == ref:
                        continue
                    rows.append(eq)
                    cols.append(sy - 1)
                    data.append(-p)

    A = sp.csr_matrix((data, (rows, cols)), shape=(n_unknowns, n_unknowns))
    sol = spla.spsolve(A, b)

    h = np.zeros((K + 1, K + 1))
    h.ravel()[1:] = sol[:-1]
    g = sol[-1]
    return h, g


def policy_improve(h: np.ndarray, K: int) -> np.ndarray:
    """
    Greedy policy improvement step:
        pi_new(x) = argmin_a [ c(x) + sum_y P(y|x,a) h(y) ]
    """
    policy = np.ones((K + 1, K + 1), dtype=np.int8)

    for i in range(K + 1):
        for j in range(K + 1):
            qvals = []
            for a in (1, 2):
                val = stage_cost(i, j)
                for (ni, nj), p in succ_probs(i, j, a, K):
                    val += p * h[ni, nj]
                qvals.append(val)

            policy[i, j] = 1 if qvals[0] <= qvals[1] else 2

    return policy


def policy_iteration_sparse(K: int, max_outer: int = 50, verbose: bool = True):
    """
    Exact policy iteration on the truncated state space {0,...,K}^2.
    """
    policy = np.ones((K + 1, K + 1), dtype=np.int8)  # initial policy: always action 1

    for outer in range(max_outer):
        h, g = policy_eval_sparse(policy, K)
        new_policy = policy_improve(h, K)

        changes = int(np.sum(new_policy != policy))
        if verbose:
            print(f"outer={outer:02d}   avg_cost={g:.9f}   changed_states={changes}")

        if changes == 0:
            return h, g, policy, outer + 1

        policy = new_policy

    return h, g, policy, max_outer



# ============================================================
# Wrapper: solve DP for a given env_cfg
# ============================================================
def _set_globals_from_cfg(env_cfg):
    """Set module globals from env_cfg before calling the DP solver.

    The DP solver in this file uses module-level globals
    (``LAMBDA1, LAMBDA2, MU1, MU2, MU3, H1, H2, B``) that the original
    ``_dp_stationary.py`` relied on. To run the solver on a user-supplied
    env_cfg we set them here.
    """
    global LAMBDA1, LAMBDA2, MU1, MU2, MU3, H1, H2, B
    LAMBDA1 = float(env_cfg["lambdas"][0])
    LAMBDA2 = float(env_cfg["lambdas"][1])
    # service_rates = (mu11, mu21, mu22).
    # In the DP model:
    #   MU1 corresponds to mu11 (server 1 → class 1)
    #   MU2 corresponds to mu21 (server 2 → class 1)
    #   MU3 corresponds to mu22 (server 2 → class 2)
    MU1 = float(env_cfg["service_rates"][0])
    MU2 = float(env_cfg["service_rates"][1])
    MU3 = float(env_cfg["service_rates"][2])
    H1 = float(env_cfg["holding_costs"][0])
    H2 = float(env_cfg["holding_costs"][1])
    B = LAMBDA1 + LAMBDA2 + MU1 + MU2 + MU3


def solve_dp(env_cfg: dict, K: int = 200, max_outer: int = 50,
             verbose: bool = False):
    """Solve the DP optimum for the stationary version of ``env_cfg``.

    Returns ``(h_opt, g_opt, policy_opt, n_outer)`` where ``policy_opt`` is
    a ``(K+1, K+1)`` array of integers in ``{1, 2}`` indexed by ``(x1, x2)``
    (1 = prioritise class 1 on server 2, 2 = prioritise class 2 on server 2).
    """
    _set_globals_from_cfg(env_cfg)
    return policy_iteration_sparse(K, max_outer=max_outer, verbose=verbose)


# ============================================================
# Policy adapters: DP policy lookup table -> env-compatible policy_fn
# ============================================================
def make_dp_policy(policy_array: np.ndarray, K: int):
    """Wrap a ``(K+1, K+1)`` DP policy table into a callable
    ``policy_fn(env, obs)`` returning action 0 or 1 (env convention).

    DP convention: policy[x1, x2] in {1, 2} (1=serve q1 on s2, 2=serve q2).
    Env convention: action in {0, 1} (0=serve q1 on s2, 1=serve q2 on s2).
    """
    def pi(env, obs):
        q1, q2 = int(obs[0]), int(obs[1])
        qi = min(q1, K)
        qj = min(q2, K)
        dp_action = int(policy_array[qi, qj])  # 1 or 2
        return dp_action - 1                    # 0 or 1
    return pi


def make_threshold_policy(threshold: int = 5):
    """Constant threshold policy: serve q1 iff ``q1 > threshold``."""
    def pi(env, obs):
        q1, q2 = int(obs[0]), int(obs[1])
        if q1 == 0 and q2 == 0:
            return 0
        if q1 == 0:
            return 1
        if q2 == 0:
            return 0
        return 0 if q1 > threshold else 1
    return pi


# ============================================================
# CLI entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="DP optimum + MC evaluation for the CS2 N-Model.",
    )
    parser.add_argument("--env-cfg-yaml", type=str, required=True,
                        help="Path to env-config YAML. The DP solver operates "
                             "on the stationary parameters (lambdas, "
                             "service_rates, holding_costs); the MC evaluation "
                             "uses the FULL cfg including any surge profile.")
    parser.add_argument("--max-q", type=int, default=200,
                        help="Queue truncation K for DP. States are in {0,...,K}^2.")
    parser.add_argument("--threshold", type=int, default=5,
                        help="Reference threshold T for the threshold policy.")
    parser.add_argument("--eval-episodes", type=int, default=200,
                        help="Number of MC episodes for evaluation.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base seed for MC episodes.")
    parser.add_argument("--label", type=str, default="dp",
                        help="Subdirectory label under --outdir.")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Base output directory. Default: "
                             "<OR_BENCH_OUTPUT_ROOT or ./runs>/cs2.")
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else (
        Path(os.environ.get("OR_BENCH_OUTPUT_ROOT", "./runs")).expanduser().resolve() / "cs2"
    )
    out_dir = outdir / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = _load_env_cfg(args.env_cfg_yaml)
    print(f"Environment: {args.env_cfg_yaml}  K1={env_cfg['K1']}  K2={env_cfg['K2']}  "
          f"T={env_cfg['horizon_T']}  preemptive={env_cfg.get('preemptive', True)}")

    print(f"\n[1] Solving DP optimum on stationary system (K={args.max_q})...")
    _, g_opt, policy_opt, n_outer = solve_dp(env_cfg, K=args.max_q,
                                              max_outer=50, verbose=False)
    print(f"  DP avg cost (stationary, infinite horizon): {g_opt:.6f}  "
          f"({n_outer} outer iterations)")

    pi_dp = make_dp_policy(policy_opt, K=args.max_q)
    pi_thr = make_threshold_policy(threshold=args.threshold)

    def env_fn(seed):
        return TwoQueueTwoServerNEnv(env_cfg, seed=seed, init_q=(0, 0))

    print(f"\n[2] MC evaluation under env_cfg ({args.eval_episodes} episodes)...")
    m_dp,  s_dp,  tc_dp,  b1_dp,  b2_dp,  _ = evaluate(env_fn, pi_dp,
                                                        episodes=args.eval_episodes,
                                                        seed=args.seed)
    m_thr, s_thr, tc_thr, b1_thr, b2_thr, _ = evaluate(env_fn, pi_thr,
                                                        episodes=args.eval_episodes,
                                                        seed=args.seed)
    print(f"  DP-optimal (MC, finite horizon)  cost_rate={m_dp:.3f} ± {s_dp:.3f}  total={tc_dp:.1f}")
    print(f"  Threshold (T={args.threshold})    cost_rate={m_thr:.3f} ± {s_thr:.3f}  total={tc_thr:.1f}")

    results = {
        "env_config": env_cfg,
        "max_q": args.max_q,
        "threshold": args.threshold,
        "dp_avg_cost_stationary": float(g_opt),
        "dp_outer_iterations": int(n_outer),
        "mc_episodes": args.eval_episodes,
        "mc_seed": args.seed,
        "dp_policy_mc": {
            "cost_rate": float(m_dp), "std": float(s_dp),
            "total_cost": float(tc_dp), "block1": float(b1_dp), "block2": float(b2_dp),
        },
        "threshold_mc": {
            "cost_rate": float(m_thr), "std": float(s_thr),
            "total_cost": float(tc_thr), "block1": float(b1_thr), "block2": float(b2_thr),
        },
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(out_dir / "dp_policy.npz",
                        policy_opt=policy_opt, max_q=args.max_q,
                        avg_cost_opt=float(g_opt))
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
