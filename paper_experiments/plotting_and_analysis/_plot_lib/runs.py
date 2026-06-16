"""Registry mapping paper figures to concrete trained-run directories.

Edit the BEST_CONFIG values if you later want to showcase a different
hyperparameter combination. File paths are absolute so notebooks and scripts
behave identically regardless of the working directory they are launched from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import os
BASE = os.environ.get("OR_BENCH_DATA_ROOT", str((__import__("pathlib").Path(__file__).resolve().parents[2] / "artifacts")))


# ---------------------------------------------------------------------------
# Case Study 1 — single server, two classes (with / without respective slowdown)
# ---------------------------------------------------------------------------


@dataclass
class CS1Scenario:
    key: str               # short id used in output file names
    title: str             # compact title ({k_1, k_2} values in math)
    sweep_dir: str
    config: str            # sub-directory under sweep_dir
    k1: int | None = None
    k2: int | None = None
    q_max_plot: int = 50
    # "final" → policy_map plotted from model_final.pt (end of training);
    # "best"  → policy_map plotted from model_best.pt (best eval during training).
    policy_checkpoint: str = "final"


CASE_STUDY_1: list[CS1Scenario] = [
    CS1Scenario(
        key="cs1_no_slow",
        title=r"$k_1 = k_2 = \infty$",
        sweep_dir=f"{BASE}/cs1/results/sweep_results_respective_slow_mu21_no_slow",
        config="relu_h64",
        k1=None, k2=None,
        policy_checkpoint="final",
    ),
    CS1Scenario(
        key="cs1_k8_k25",
        title=r"$k_1 = 8,\ k_2 = 25$",
        sweep_dir=f"{BASE}/cs1/results/sweep_results_respective_slow_mu21_k8_k25",
        config="seed_42",
        k1=8, k2=25,
        policy_checkpoint="final",
    ),
    CS1Scenario(
        key="cs1_k8_k200",
        title=r"$k_1 = 8,\ k_2 = 200$",
        sweep_dir=f"{BASE}/cs1/results/sweep_results_respective_slow_mu21_k8_k200",
        config="seed_42",
        k1=8, k2=200,
        policy_checkpoint="final",
    ),
    CS1Scenario(
        key="cs1_k10_k10",
        title=r"$k_1 = k_2 = 10$",
        sweep_dir=f"{BASE}/cs1/results/sweep_results_respective_slow_mu21_k10_k10",
        config="warmup_20",
        k1=10, k2=10,
        policy_checkpoint="final",
    ),
    CS1Scenario(
        key="cs1_k20_k20",
        title=r"$k_1 = k_2 = 20$",
        sweep_dir=f"{BASE}/cs1/results/sweep_results_respective_slow_mu21_k20_k20",
        config="lr_linear_decay",
        k1=20, k2=20,
        policy_checkpoint="final",
    ),
]


# ---------------------------------------------------------------------------
# Case Study 2 — N-model (stationary + time-varying)
# ---------------------------------------------------------------------------


@dataclass
class CS2Scenario:
    key: str
    title: str
    run_dir: str
    q_max_plot: int = 50
    time_slices: list[float] = field(default_factory=list)
    dp_npz: str | None = None
    dp_plot_max: int = 60
    # "final" → policy map from model_final.pt (default, matches CS-1);
    # "best"  → model_best.pt.
    policy_checkpoint: str = "final"


CASE_STUDY_2_STATIONARY = CS2Scenario(
    key="cs2_stationary",
    title=r"N-network, stationary arrivals",
    run_dir=f"{BASE}/cs2/results/original_setting_same_as_paper"
            f"/sweep_results_2Q2SN_all_main_setting_same_as_paper_service_rate_1_0.5"
            f"/relu_paper_500",
    q_max_plot=50,
    dp_npz=f"{BASE}/cs2/results/original_setting_changed_service_rates_arrival_rates"
           f"/try_differenet_combinations"
           f"/n_model_dp_l1_0.95_l2_0.8_mu1_1.0_mu2_1.0_mu3_1.0_h1_10.0_h2_1.0_results.npz",
    dp_plot_max=60,
)


CASE_STUDY_2_TIMEVARYING: list[CS2Scenario] = [
    # No surge — stationary arrivals, no time in state. Serves as the
    # "baseline" N-network run under the new preemptive settings. The DP
    # baseline was solved offline via paper_plots/dp_outputs/run_dp_nosurge.py.
    CS2Scenario(
        key="cs2_nosurge",
        title=r"N-network (stationary, no surge)",
        run_dir=f"{BASE}/cs2/results"
                f"/sweep_results_timevarying_parallel_runs_preemptive_brand_new_settings_no_surge"
                f"/setA_vlr_3e4_clip010",
        q_max_plot=50,
        time_slices=[],    # empty → render a single (q_1, q_2) policy map
        dp_npz=f"{BASE}/paper_plots/dp_outputs/n_model_dp_nosurge_results.npz",
        dp_plot_max=50,
    ),
    # Service-rate surge on μ_21 during t ∈ [0.4T, 0.8T]; uses time-in-state.
    CS2Scenario(
        key="cs2_svc_surge",
        title=r"N-network, service-rate surge on $\mu_{21}$",
        run_dir=f"{BASE}/cs2/results"
                f"/sweep_results_new_configs_scratch_surge_svc_mu21"
                f"/setA_slow_decay",
        q_max_plot=50,
        time_slices=[0.2, 0.5, 0.8],
    ),
]


# Baseline display aliases (for pretty legends)
BASELINE_DISPLAY = {
    "cmu": r"$c\mu$-rule",
    "random": "Random",
    "rev_cmu": r"Reverse $c\mu$",
    "q1_priority": r"$Q_1$ priority",
    "q2_priority": r"$Q_2$ priority",
    "affine_threshold": "Affine threshold",
    "normalized_threshold": "Normalized threshold",
    "dp_threshold_q1_2": r"Asymptotic threshold ($q_1 > 2$)",
    "dp_threshold_q1_11": r"Asymptotic threshold ($q_1 > 11$)",
    "dp_threshold_q1_5": r"Asymptotic threshold ($q_1 > 5$)",
}
