"""Central data-location helper for the paper_experiments.plotting_and_analysis pipeline.

The analysis scripts read training-run outputs (``results.json``, model
checkpoints, DP solutions, CSV summaries, etc.) from a single root directory.
The internal codebase had this root hard-coded to
``/shared/share_mala/daksh/OR_benchmark/``; we make it configurable here.

Resolution order
----------------
1. ``OR_BENCH_DATA_ROOT`` environment variable (if set).
2. ``paper_experiments/artifacts/`` shipped with this repo (small CSV/JSON/npz
   artifacts that are sufficient for re-rendering figures via Tier 1).
3. ``./runs/`` relative to the current working directory (where Tier 2/3
   training writes its outputs).

The directory layout *under* the data root mirrors the original codebase:
``<root>/cs1/results/<sweep_name>/<config>/results.json``,
``<root>/cs2/results/<sweep_name>/<config>/results.json``,
``<root>/cs2/dp_policies/*.npz``,
``<root>/cs1/summaries/*.csv``, etc.
"""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    """Return the directory that contains training outputs.

    See module docstring for resolution order.
    """
    env = os.environ.get("OR_BENCH_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()

    # default: shipped artifacts under paper_experiments/artifacts/
    here = Path(__file__).resolve()
    artifacts = here.parents[1] / "artifacts"
    if artifacts.exists():
        return artifacts

    return Path.cwd() / "runs"


def cs1_root() -> Path:
    """Path to CS1 training outputs (mirrors `Case-study-1/`)."""
    return data_root() / "cs1" / "results"


def cs2_root() -> Path:
    """Path to CS2 training outputs (mirrors `Case-study-2/`)."""
    return data_root() / "cs2" / "results"
