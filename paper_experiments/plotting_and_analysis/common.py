"""Shared utilities for benchmark-revealed-dimensions experiments (Exps 1-7).

Each experiment script imports from here to load completed sweep data uniformly
across Case Study 1 and Case Study 2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


# Data root resolution is centralized in _data_root.py so this module is
# usable both in the in-repo (artifacts) and post-training (./runs/) layouts.
from ._data_root import cs1_root as _cs1_root, cs2_root as _cs2_root  # noqa: E402

# Where regenerated figures land. We write into the paper_experiments/figures/
# directory at the top of this package; create it if missing.
FIGS_DIR = Path(__file__).resolve().parents[1] / "figures"
FIGS_DIR.mkdir(exist_ok=True)

ANALYSIS_DIR = FIGS_DIR / "analysis"
ANALYSIS_DIR.mkdir(exist_ok=True)


# ── Instance family definitions ─────────────────────────────────────────────

# Case Study 1: 5 wait-dependent-service instances
CS1_SWEEPS_DIR = _cs1_root()
CS1_INSTANCES = {
    "k8_k25":   CS1_SWEEPS_DIR / "sweep_results_respective_slow_mu21_k8_k25",
    "k8_k200":  CS1_SWEEPS_DIR / "sweep_results_respective_slow_mu21_k8_k200",
    "k10_k10":  CS1_SWEEPS_DIR / "sweep_results_respective_slow_mu21_k10_k10",
    "k20_k20":  CS1_SWEEPS_DIR / "sweep_results_respective_slow_mu21_k20_k20",
    "no_slow":  CS1_SWEEPS_DIR / "sweep_results_respective_slow_mu21_no_slow",
}

# Case Study 2: 2 surge instances (per user: only these two completed sweeps)
CS2_SWEEPS_DIR = _cs2_root()
CS2_INSTANCES = {
    "no_surge":       CS2_SWEEPS_DIR / "sweep_results_timevarying_parallel_runs_preemptive_brand_new_settings_no_surge",
    "surge_svc_mu21": CS2_SWEEPS_DIR / "sweep_results_timevarying_parallel_runs_preemptive_svc_mu21_surge_svc_mu21",
}

# Hyperparameters tracked for HP-stability analysis
HP_KEYS = [
    "lr_policy", "clip_ratio", "episodes_per_batch", "hidden",
    "update_epochs", "ent_coef", "obs_scale", "activation",
    "lr_value", "kl_target", "lr_min_frac", "lr_decay_type",
]


@dataclass
class RunData:
    """One completed PPO training run."""
    instance: str
    config: str
    best_eval: float          # lower is better
    final_cost: float
    best_cost: float
    hyperparams: dict         # subset of HP_KEYS
    baselines: dict           # baseline_name -> cost_rate (mean)
    eval_updates: list[int]   # from hist
    eval_costs: list[float]   # from hist
    env_config: dict
    full_results: dict        # raw results.json, for deep dives

    @property
    def n_updates(self) -> int:
        return self.hyperparams.get("total_updates", 0)


def _load_run(run_dir: Path, instance: str) -> RunData | None:
    """Load one config's results.json from a sweep instance directory."""
    results_path = run_dir / "results.json"
    if not results_path.exists():
        return None
    try:
        r = json.loads(results_path.read_text())
    except json.JSONDecodeError:
        return None

    cfg = r.get("ppo_config", {})
    hist = r.get("hist", {}) or {}
    return RunData(
        instance=instance,
        config=r.get("config_name", run_dir.name),
        best_eval=float(r.get("best_eval", float("inf"))),
        final_cost=float(r.get("ppo_final", {}).get("cost_rate", float("inf"))),
        best_cost=float(r.get("ppo_best", {}).get("cost_rate", float("inf"))),
        hyperparams={k: cfg.get(k) for k in HP_KEYS if k in cfg} | {"total_updates": cfg.get("total_updates")},
        baselines={k: v.get("cost_rate") for k, v in (r.get("baselines") or {}).items()},
        eval_updates=list(hist.get("eval_update_idx", []) or []),
        eval_costs=list(hist.get("eval_cost_rate", []) or []),
        env_config=r.get("env_config", {}),
        full_results=r,
    )


def load_instance(instance_dir: Path, instance_name: str) -> list[RunData]:
    """Load all completed runs in one sweep directory."""
    if not instance_dir.exists():
        return []
    runs = []
    for d in sorted(instance_dir.iterdir()):
        if not d.is_dir():
            continue
        run = _load_run(d, instance_name)
        if run is not None:
            runs.append(run)
    return runs


def load_case_study(case_study: str) -> dict[str, list[RunData]]:
    """Load all completed runs across all instances in a case study.

    Returns {instance_name: [RunData, ...]}.
    """
    mapping = {"CS1": CS1_INSTANCES, "CS2": CS2_INSTANCES}[case_study.upper()]
    return {name: load_instance(path, name) for name, path in mapping.items()}


def common_configs(runs_by_instance: dict[str, list[RunData]]) -> list[str]:
    """Return configs present in *every* instance (for apples-to-apples comparison)."""
    sets = [{r.config for r in runs} for runs in runs_by_instance.values() if runs]
    if not sets:
        return []
    shared = set.intersection(*sets)
    # Preserve a stable order (sorted)
    return sorted(shared)


def union_configs(runs_by_instance: dict[str, list[RunData]]) -> list[str]:
    all_cfgs: set[str] = set()
    for runs in runs_by_instance.values():
        all_cfgs.update(r.config for r in runs)
    return sorted(all_cfgs)


def cost_matrix(runs_by_instance: dict[str, list[RunData]],
                configs: list[str] | None = None,
                metric: str = "best_eval") -> tuple[list[str], list[str], list[list[float]]]:
    """Build a (config × instance) cost matrix.

    metric ∈ {"best_eval", "final_cost", "best_cost"}.
    Missing cells are filled with None.
    """
    if configs is None:
        configs = union_configs(runs_by_instance)
    instances = list(runs_by_instance.keys())
    matrix: list[list[float]] = []
    for cfg in configs:
        row = []
        for inst in instances:
            runs = runs_by_instance[inst]
            found = next((r for r in runs if r.config == cfg), None)
            row.append(None if found is None else getattr(found, metric))
        matrix.append(row)
    return configs, instances, matrix


def rank_matrix(matrix: list[list[float]]) -> list[list[float]]:
    """For each column (instance), rank the configs (1 = best, lowest cost).

    None cells stay None.
    """
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    ranks = [[None] * n_cols for _ in range(n_rows)]
    for c in range(n_cols):
        col = [(matrix[r][c], r) for r in range(n_rows) if matrix[r][c] is not None]
        col.sort(key=lambda t: t[0])
        for pos, (_, r) in enumerate(col, start=1):
            ranks[r][c] = pos
    return ranks


def kendall_tau(x: list[float], y: list[float]) -> float:
    """Kendall's τ-b on concordant pairs; handles ties."""
    assert len(x) == len(y)
    valid = [(xi, yi) for xi, yi in zip(x, y) if xi is not None and yi is not None]
    n = len(valid)
    if n < 2:
        return float("nan")
    concordant = discordant = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = valid[i][0] - valid[j][0]
            dy = valid[i][1] - valid[j][1]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
                continue
            if dy == 0:
                ty += 1
                continue
            if (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denom = ((concordant + discordant + tx) * (concordant + discordant + ty)) ** 0.5
    if denom == 0:
        return float("nan")
    return (concordant - discordant) / denom
