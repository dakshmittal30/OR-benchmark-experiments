# `or_benchmark.cs1` , Two-class single-server queue

A single server faces two Poisson streams (classes 1 and 2) and decides which
class to serve at each completion. Under classical assumptions the optimal
policy is the c𝜇-rule. We perturb the setting with a **state-dependent
service slowdown**: when q<sub>i</sub> ≥ k<sub>i</sub>, μ<sub>i</sub> drops to
β·μ<sub>i</sub>.

Service is **non-preemptive**: once a class starts being served, the sampled
service time runs to completion. Decisions are made at service completions
(and at arrivals into an empty system). The c𝜇-rule comparison on the
website is implemented under this convention.

## Modules

The library ships logic only , no paper-specific instances live here.
Defaults that *are* sensible (the PPO/REINFORCE hyperparameter values) come
from each algorithm's `Config` dataclass field defaults. The paper's
specific environment instances and hyperparameter sweep configurations live
in `paper_experiments/configs/networks/*.yaml` and
`paper_experiments/configs/hyperparam_sweeps/*.yaml` respectively, and are
passed in on the command line. A minimal generic example , one env, one
PPO config, one REINFORCE config, two demo scripts , lives in `examples/`
(see the section at the end of this file).

| Module | Purpose |
| --- | --- |
| `env.py` | `TwoClassAsymmetricSlowdownEnv` , the simulator. Non-preemptive service. The `work_conservation` flag (read from `cfg`) switches between the classical substitute-on-infeasible behaviour and the no-work-conservation idle-on-infeasible behaviour. |
| `baselines.py` | `policy_random`, `make_static_cmu_policy`, `make_reverse_cmu_policy` , the three baselines evaluated alongside every training run. |
| `policy.py` | `ActorCritic` (PPO's separate-trunk policy/value net, Tanh default), `PolicyNet` (REINFORCE's single-trunk policy-only net, ReLU default), plus `obs_encode` and `mask_logits` (with `work_conservation` flag). |
| `evaluation.py` | `evaluate`, `simulate_trajectory` , Monte-Carlo evaluation and per-episode trajectory replay. |
| `helper.py` | Mixed helpers: plot/render, PPO schedules (`_lr_schedule`, `_ent_schedule`, `_decay`), config loading (`_load_env_cfg`), and post-run summary writing (`generate_summary`). |
| `training_ppo.py` | The `PPOConfig` dataclass + the PPO loop (`ppo_train`), experiment driver (`run_experiment`), and `main` CLI entry point. Also exposes `EVAL_SEED`, `TRAIN_SEED_OFFSET`, `BASELINE_EVAL_SEED`. |
| `experiment_ppo_work_cons.py` | Thin shim that dispatches into `training_ppo.main` with `work_conservation=True`. |
| `experiment_ppo_no_work_cons.py` | Thin shim that dispatches into `training_ppo.main` with `work_conservation=False`. |
| `training_reinforce.py` | The `ReinforceConfig` dataclass + REINFORCE loop (`reinforce_train`), experiment driver, and `main` CLI entry point. Uses `PolicyNet`. |
| `experiment_reinforce_baseline.py` | Thin shim that dispatches into `training_reinforce.main` with `with_baseline=True` (batch-mean variance reduction). |
| `experiment_reinforce_nobaseline.py` | Thin shim that dispatches into `training_reinforce.main` with `with_baseline=False` (raw reward-to-go). |

Pathwise gradient is intentionally absent , the differentiable simulation
used elsewhere (QueueTorch) does not work for the wait-dependent service of
CS1.

## Running an experiment

### 1. Write your env YAML

The schema is the env's `cfg` dict, flat:

```yaml
# my_env.yaml
lambdas:        [0.75, 0.75]        # arrival rates per class
mu_normal:      [2.0,  2.1]         # service rates (when below threshold)
holding_costs:  [1.0,  1.0]         # h_1, h_2
horizon_T:      600.0               # episode horizon
k1:             10                  # slowdown threshold for class 1
k2:             10                  # slowdown threshold for class 2
beta:           [0.1,  0.1]         # multiplicative slowdown when q_i >= k_i
queue_capacity: 150                 # arrivals beyond this are dropped
```

Use any file from `paper_experiments/configs/networks/cs1_*.yaml` as a
template (the 5 paper instances are all in this schema).

### 2. Pick a runner pattern

**A , all-CLI flags (no algo YAML).** Defaults come from each `Config`
dataclass; only override what you want.

```bash
# PPO (work-conserving, the standard variant)
python -m or_benchmark.cs1.experiment_ppo_work_cons \
  --env-cfg-yaml my_env.yaml \
  --label my_run \
  --lr-policy 1e-4 --clip-ratio 0.2 \
  --episodes-per-batch 50 --total-updates 500 --activation tanh

# PPO ablation (no mask / no work-conservation)
python -m or_benchmark.cs1.experiment_ppo_no_work_cons \
  --env-cfg-yaml my_env.yaml --label my_ablation

# REINFORCE with batch-mean baseline
python -m or_benchmark.cs1.experiment_reinforce_baseline \
  --env-cfg-yaml my_env.yaml --label my_reinforce \
  --lr 3e-4 --batch-episodes 20 --total-updates 300

# REINFORCE without any baseline
python -m or_benchmark.cs1.experiment_reinforce_nobaseline \
  --env-cfg-yaml my_env.yaml --label my_reinforce_nb
```

Run `--help` on any entry point to see every config field as a `--flag`.

**B , algo config from YAML.** Write a second YAML with the algo
hyperparameters:

```yaml
# my_ppo.yaml
lr_policy: 1e-4
clip_ratio: 0.2
episodes_per_batch: 50
total_updates: 500
activation: tanh
hidden: 64
```

```bash
python -m or_benchmark.cs1.experiment_ppo_work_cons \
  --env-cfg-yaml my_env.yaml \
  --ppo-cfg-yaml my_ppo.yaml \
  --label my_run
```

Individual `--<field>` flags take precedence over the YAML when both are
passed. The REINFORCE shims accept `--reinforce-cfg-yaml` symmetrically.

**C , programmatic (from your own Python).**

```python
from or_benchmark.cs1.training_ppo import PPOConfig, run_experiment
from or_benchmark.cs1.helper import _load_env_cfg

env_cfg = _load_env_cfg("my_env.yaml")              # or write the dict literally
ppo_cfg = PPOConfig(lr_policy=1e-4, clip_ratio=0.2, episodes_per_batch=50)
run_experiment("my_run", ppo_cfg, "./runs/cs1/my_run",
               env_config=env_cfg, work_conservation=True)
```

REINFORCE is the same shape with `training_reinforce.ReinforceConfig` and
`with_baseline=True/False`.

### 3. Where outputs go

By default: `./runs/cs1/<label>/`.

Override the root via env var:

```bash
OR_BENCH_OUTPUT_ROOT=/scratch/$USER/or_bench \
  python -m or_benchmark.cs1.experiment_ppo_work_cons --env-cfg-yaml my_env.yaml --label my_run
# , /scratch/$USER/or_bench/cs1/my_run/
```

Or pass `--outdir /some/path` explicitly (the env var is ignored when
`--outdir` is given).

Each run writes:
- `results.json` , final policy cost, baseline costs (c𝜇, random,
  reverse-c𝜇), per-iteration training history, resolved config.
- `model_best.pt`, `model_final.pt` , checkpoints (PPO; REINFORCE writes
  `model_final.pt` only).
- `hist.pkl` , raw training history (also embedded in `results.json`).
- Per-checkpoint plots + policy maps under `checkpoints/u####/` (PPO only).

### Quick sanity check before a real run

```bash
python -m or_benchmark.cs1.experiment_ppo_work_cons \
  --env-cfg-yaml paper_experiments/configs/networks/cs1_slowdown_symmetric.yaml \
  --label smoke_test \
  --total-updates 2 --episodes-per-batch 4 --eval-episodes 10
```

If that produces a `results.json` under `./runs/cs1/smoke_test/`, the
install is working.

## `examples/`

A minimal self-contained quickstart inside the package. Two YAMLs and two
shell scripts that exercise PPO and REINFORCE on a generic example env (not
one of the paper's 5 instances).

| File | Purpose |
| --- | --- |
| `env.yaml` | A generic example env config matching `TwoClassAsymmetricSlowdownEnv`'s `cfg` schema. |
| `ppo_config.yaml` | An example PPO override file. Demonstrates the `--ppo-cfg-yaml` path. |
| `reinforce_config.yaml` | An example REINFORCE override file. Demonstrates the `--reinforce-cfg-yaml` path. |
| `ppo_run.sh` | One-line invocation: PPO (work-conserving) on `env.yaml` + `ppo_config.yaml`. |
| `reinforce_run.sh` | One-line invocation: REINFORCE (with baseline) on `env.yaml` + `reinforce_config.yaml`. |

Run from anywhere:

```bash
bash src/or_benchmark/cs1/examples/ppo_run.sh
bash src/or_benchmark/cs1/examples/reinforce_run.sh
```

Outputs land under `./runs/cs1/example_ppo/` and `./runs/cs1/example_reinforce/`.
