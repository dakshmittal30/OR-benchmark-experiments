# `or_benchmark.cs2` , Two-queue, two-server N-Model

Two job classes share two servers in an N topology (Harrison 1998):

- Server 1 is dedicated to class 1.
- Server 2 is flexible , it can serve either class. The agent's only
  decision is which class Server 2 should serve.

We perturb the stationary system with a **service-rate surge**: in a
window in the middle of the horizon, ``mu_21`` (server 2 -> class 1) drops
to a fraction of its base value. The agent observes either ``[q1, q2]``
(stationary) or ``[q1, q2, t/T]`` (when ``use_time_in_state=True``).

The env supports two orthogonal toggles:

- ``cfg["preemptive"]`` , whether server 2 may preempt mid-service when
  the policy's chosen action changes.
- ``cfg["work_conservation"]`` , whether server 2 falls back to the
  non-empty class when the policy picks an empty one (``True``, classical),
  or simply idles (``False``, the no-mask ablation).

## Modules

| Module | Purpose |
| --- | --- |
| `env.py` | `TwoQueueTwoServerNEnv` , the simulator. Preemption + work-conservation flags live in `cfg`. Stationary vs surge controlled by `arrival_profile` / `service_profile` in `cfg`. |
| `baselines.py` | `policy_random`, `policy_q1_priority`, `policy_q2_priority`, `make_affine_threshold_policy`, `make_q1_threshold_policy`, `make_normalized_threshold_policy`. |
| `policy.py` | `ActorCritic` (PPO, separate trunks, Tanh default), `PolicyNet` (REINFORCE, single trunk, ReLU default), plus `obs_encode` and `mask_logits` (with `work_conservation` flag). |
| `evaluation.py` | `evaluate`, `simulate_trajectory`. |
| `helper.py` | Mixed helpers: plot/render (`save_training_plots`, `save_policy_maps`, `_save_single_policy_trajectories`), PPO schedules (`_lr_schedule`, `_ent_schedule`, `_decay`), config loading (`_load_env_cfg`), and post-run summary writing (`generate_summary`). |
| `dp_baseline.py` | DP solver (`solve_dp`, policy iteration via uniformisation + sparse linear algebra) **and** MC evaluation of the DP-derived policy on the standard env (so DP and PPO see the same physics). The solver assumes stationary infinite-horizon; the resulting policy can be MC-evaluated under stationary or surge cfg. |
| `training_ppo.py` | `PPOConfig` dataclass + PPO loop (`ppo_train`), experiment driver, and `main` CLI entry point. Exposes `EVAL_SEED`, `TRAIN_SEED_OFFSET`. |
| `experiment_ppo_work_cons.py` | Thin shim that dispatches into `training_ppo.main` with `work_conservation=True`. |
| `experiment_ppo_no_work_cons.py` | Thin shim that dispatches into `training_ppo.main` with `work_conservation=False`. |
| `training_reinforce.py` | `ReinforceConfig` + REINFORCE loop, experiment driver, and `main` CLI entry point. Uses `PolicyNet`. |
| `experiment_reinforce_baseline.py` | Thin shim that dispatches into `training_reinforce.main` with `with_baseline=True`. |
| `experiment_reinforce_nobaseline.py` | Thin shim that dispatches into `training_reinforce.main` with `with_baseline=False`. |
| `training_pathwise.py` | Thin wrapper around the QueueTorch CLI. **Stationary-only** , the differentiable simulator does not support surge regimes. |
| `experiment_pathwise.py` | Thin shim that forwards into `training_pathwise.main()`. |

## Running an experiment

### 1. Write your env YAML

The schema is the env's `cfg` dict, flat:

```yaml
# my_env.yaml
lambdas:           [0.9, 0.8]
service_rates:     [1.0, 1.0, 1.0]      # (mu_11, mu_21, mu_22)
holding_costs:     [10.0, 1.0]
K1:                10000
K2:                10000
horizon_T:         5000.0
preemptive:        true
use_time_in_state: false
arrival_profile:
  - [0.00, 1.00, [1.0, 1.0]]
service_profile:
  - [0.00, 1.00, [1.0, 1.0, 1.0]]
```

A surge scenario just splits the relevant profile into more intervals:

```yaml
# my_surge_env.yaml , mu_21 drops to 0.4x during [0.35, 0.70] of T
use_time_in_state: true
service_profile:
  - [0.00, 0.35, [1.0, 1.0, 1.0]]
  - [0.35, 0.70, [1.0, 0.4, 1.0]]
  - [0.70, 1.00, [1.0, 1.0, 1.0]]
```

Use any file from `paper_experiments/configs/networks/cs2_*.yaml` as a
template.

### 2. Pick a runner pattern

**A , all-CLI flags.** Defaults come from each `Config` dataclass:

```bash
# PPO (work-conserving, the standard variant)
python -m or_benchmark.cs2.experiment_ppo_work_cons \
  --env-cfg-yaml my_env.yaml \
  --label my_run \
  --lr-policy 5e-4 --clip-ratio 0.2 \
  --episodes-per-batch 50 --total-updates 500

# PPO ablation (no mask / no work-conservation)
python -m or_benchmark.cs2.experiment_ppo_no_work_cons \
  --env-cfg-yaml my_env.yaml --label my_ablation

# REINFORCE with batch-mean baseline
python -m or_benchmark.cs2.experiment_reinforce_baseline \
  --env-cfg-yaml my_env.yaml --label my_reinforce \
  --lr 5e-4 --batch-episodes 50 --total-updates 500

# REINFORCE without baseline
python -m or_benchmark.cs2.experiment_reinforce_nobaseline \
  --env-cfg-yaml my_env.yaml --label my_reinforce_nb

# Pathwise gradient (stationary only, requires QueueTorch)
python -m or_benchmark.cs2.experiment_pathwise [QueueTorch flags]

# DP optimum + MC evaluation on the env
python -m or_benchmark.cs2.dp_baseline \
  --env-cfg-yaml my_env.yaml --max-q 200 --threshold 5 --label my_dp
```

`--help` on any entry point lists every config field as a `--flag`.

**B , algo config from YAML.** Write a second YAML with PPO/REINFORCE
hyperparameters, then:

```bash
python -m or_benchmark.cs2.experiment_ppo_work_cons \
  --env-cfg-yaml my_env.yaml --ppo-cfg-yaml my_ppo.yaml --label my_run
```

Individual `--<field>` flags take precedence over the YAML when both are
passed. REINFORCE accepts `--reinforce-cfg-yaml` symmetrically.

**C , programmatic.**

```python
from or_benchmark.cs2.training_ppo import PPOConfig, run_experiment
from or_benchmark.cs2.helper import _load_env_cfg

env_cfg = _load_env_cfg("my_env.yaml")
ppo_cfg = PPOConfig(lr_policy=5e-4, clip_ratio=0.2, episodes_per_batch=50)
run_experiment("my_run", ppo_cfg, "./runs/cs2/my_run",
               env_config=env_cfg, work_conservation=True)
```

REINFORCE is the same shape with `training_reinforce.ReinforceConfig` and
`with_baseline=True/False`. The DP solver exposes `solve_dp(env_cfg, K)`.

### 3. Where outputs go

By default: `./runs/cs2/<label>/`. Override with the env var:

```bash
OR_BENCH_OUTPUT_ROOT=/scratch/$USER/or_bench \
  python -m or_benchmark.cs2.experiment_ppo_work_cons --env-cfg-yaml my_env.yaml --label my_run
# , /scratch/$USER/or_bench/cs2/my_run/
```

Or pass `--outdir /some/path` explicitly (the env var is ignored when
`--outdir` is given).

## Algorithm matrix at a glance

| Algorithm | Variants | Stationary? | Surge? | Entry point |
| --- | --- | --- | --- | --- |
| PPO | mask + work-cons / no-mask + no-work-cons | yes | yes | `experiment_ppo_work_cons` / `experiment_ppo_no_work_cons` |
| REINFORCE | with batch-mean baseline / no baseline | yes | yes | `experiment_reinforce_baseline` / `experiment_reinforce_nobaseline` |
| Pathwise (QueueTorch) | , | yes | **no** | `experiment_pathwise` |
| DP optimum + MC eval | , | DP solves stationary; eval on either | yes | `dp_baseline` |

## `examples/`

A minimal self-contained quickstart inside the package.

| File | Purpose |
| --- | --- |
| `env_stationary.yaml` | Generic stationary example env. |
| `env_surge.yaml` | Generic surge example env (mu_21 drops to 0.4x mid-horizon). |
| `ppo_config.yaml` | Demo PPO overrides. |
| `reinforce_config.yaml` | Demo REINFORCE overrides. |
| `ppo_run.sh` | Invokes PPO (work-conserving) on `env_stationary.yaml`. |
| `reinforce_run.sh` | Invokes REINFORCE (with baseline) on `env_stationary.yaml`. |
| `dp_run.sh` | Solves DP + MC-evaluates on `env_stationary.yaml`. |
| `pathwise_run.sh` | Trains pathwise (QueueTorch) on the bundled `n_model` + `ppg_softmax` configs. Stationary only. |

Run from anywhere:

```bash
bash src/or_benchmark/cs2/examples/ppo_run.sh
bash src/or_benchmark/cs2/examples/reinforce_run.sh
bash src/or_benchmark/cs2/examples/dp_run.sh
bash src/or_benchmark/cs2/examples/pathwise_run.sh
```
