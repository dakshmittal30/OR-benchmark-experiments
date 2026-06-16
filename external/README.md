# External dependencies

We vendor exactly one upstream package here.

## QueueTorch

[**QueueTorch**](https://github.com/DifferentiableQueue/QueueTorch) is a
PyTorch-based package for differentiable queueing-network control. It powers
the pathwise-gradient curve in the *Algorithm families* comparison on the
companion website (the N-Model T = 5000 figure).

| Field | Value |
| --- | --- |
| Upstream | https://github.com/DifferentiableQueue/QueueTorch |
| Vendored commit | `73faa40` |
| Upstream license | MIT (preserved verbatim under [`QueueTorch/LICENSE`](QueueTorch/LICENSE)) |
| Why vendored | The local copy contains modifications we rely on; we cannot simply `pip install queuetorch` from PyPI. |

### Install

If you set up the env with `conda env create -f environment.yml`, this is
installed automatically (the env file bundles the editable install). Pip-only
users run:

```bash
pip install -e external/QueueTorch
```

This is necessary for:

- `or_benchmark.cs2.other_algorithms.train_pathwise` (the library wrapper).
- `paper_experiments/scripts/train/cs2/pathwise.sh` (the paper reproduction
  shell script).
- `paper_experiments/plotting_and_analysis/algorithm_families.py` (which reads
  `external/QueueTorch/loss/*.json` files produced by the pathwise trainer).

### What we changed locally

Document local edits here as they are made. The vendored copy was forked at
commit `73faa40`; diff against upstream to enumerate the changes:

```bash
git -C external/QueueTorch diff 73faa40 -- .
```

(If you fresh-clone this repo and the diff is empty, no local modifications
remain.)

## QGym

[QGym](https://github.com/...) was used during exploration in the internal
codebase but is **not** required for any figure on the companion website.
It is intentionally not vendored here.
