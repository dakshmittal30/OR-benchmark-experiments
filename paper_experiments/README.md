# Paper experiments

This directory holds everything needed to reproduce the specific results
shown on the [companion website](https://dakshmittal30.github.io/OR-benchmark-website/):
the figure-generation pipeline, the configs that were actually run, the
orchestration shell scripts, and the small precomputed artifacts.

The reusable library (the env, trainers, baselines) lives one level up under
`src/or_benchmark/`. This directory is the *recipe* that turns the library
into the website's figures.

## Layout

```
paper_experiments/
├── plotting_and_analysis/  # figure-generation scripts (one per website figure)
├── configs/                # network configs, sweep grids, final per-figure configs
├── scripts/                # shell entry points (training sweeps + figure driver)
├── artifacts/              # small precomputed inputs (DP solutions, CSV summaries)
├── figures/                # output landing zone (gitignored)
└── docs/                   # running_experiments.md (figure map + data layout + compute budget)
```

## Tier 1 — re-render the figures (no GPU)

```bash
bash scripts/fetch_artifacts.sh        # download larger result tarballs from GitHub Releases
bash scripts/make_figures.sh           # runs every plotting_and_analysis/*.py script
ls figures/
```

See `docs/running_experiments.md` for the table mapping each website figure to
its analysis script.

## Tier 2 — retrain one experiment

Pick a single-config shell script under `scripts/train/<cs>/`, run it, then
invoke the matching analysis script:

```bash
bash scripts/train/cs1/ppo_single_symmetric.sh
python -m paper_experiments.plotting_and_analysis.two_class_queue_policies --instance symmetric
```

> ⚠️ **Caveat — training-to-analysis bridge not wired.** Training scripts write
> `results.json` to `$OR_BENCH_OUTPUT_ROOT/cs{1,2}/<label>/`, while analysis
> scripts read from the legacy `$OR_BENCH_DATA_ROOT/cs{1,2}/results/<sweep>/<config>/`
> layout. Schemas match, but directory shapes differ. Running the two
> commands back-to-back will currently fail with "no runs found" unless you
> manually relocate the fresh outputs (or point `OR_BENCH_DATA_ROOT` at a
> tree already in the expected shape — e.g., `artifacts/`). See the
> *Known limitation* callout in [`docs/running_experiments.md`](docs/running_experiments.md).

## Tier 3 — full retrain

Run every script under `scripts/train/cs1/` and `scripts/train/cs2/`
sequentially. See the *Compute budget* section of `docs/running_experiments.md`
for wall-time estimates.
