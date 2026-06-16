"""or_benchmark — reusable code for two canonical queueing case studies.

Subpackages
-----------
- :mod:`or_benchmark.cs1` — two-class single-server queue.
- :mod:`or_benchmark.cs2` — N-Model.

Each subpackage contains its own ``experiment_*`` CLI shims, a shared
``training_*`` trainer per algorithm, baselines, and a policy module. See
the per-area READMEs for the argparse interfaces.
"""

__version__ = "0.1.0"
