# Reproduction

Use the existing repository, Wikipedia data, immutable Final1985 files, and earlier FEX1/FEX2/FEX3/FEX4/H0 infrastructure. Full paths and SHA-256 digests for all three checkpoints are in the manifest. The local TemGX environment has the required float64 CPU PyTorch and numerical packages. FEX4's pinned TGNNSHAP author-source cache and SHAP 0.47.2 are required. H1 uses the published solver through a native raw-feature valuation. [Checkpoint manifest](CHECKPOINT_MANIFEST.json) · [Solver setup](../tgn_feature_explainer_fex4/source/setup_published.sh)

## Verify archived measurements

From this directory, with the TemGX environment activated:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python source/check_archive.py
python source/verify_joint_metrics.py dev
python source/verify_joint_metrics.py test
```

These steps verify releases, raw scores, calibration-mask overlap, native values and query-cluster uncertainty. Inspect runs/test/QUERY/seedN/PANEL. In predictions.npz the columns of bits specify raw addresses using the event order and columns in locks/panels.json. An original address is (events[column // 172], column % 172). The suffix _credit denotes a signed per-coordinate score; the un-suffixed arrays are predicted logit losses for the requested masks. exact.npz stores independently evaluated group, serial replay and fresh nomination logits. To reconstruct removal effects, subtract the group logit from the factual logit. [Locked addresses and requests](locks/panels.json) · [Evaluation arrays](runs/test/)

## Fresh run

To preserve the archive, create a **fresh sibling directory** under explore_outputs. Copy the source directory, RESEARCH_QUESTION.md, and audit/registration.md to their same relative paths. Create empty tables, locks, traces, contexts, runs, logs, figures and audit directories. The scripts resolve inherited code and fitting data through their siblings. Execute the commands below in the new directory. A new run can have different elapsed times or process RSS. A release is intentionally created once. Run the development gate before any confirmation scoring and preserve its verdict.

```bash
python source/census.py
python source/enroll.py
python source/summarize_census.py
python source/path_length_histogram.py
python source/validate_population.py
python source/workload.py
python source/verify_enrollment.py
for s in 11 29 47; do python source/native_h1.py "$s"; done
python source/broad_replay.py register
python source/profile_native.py
python source/validate_native.py dev 11 panel
python source/validate_coalitions.py dev 11
python source/broad_replay.py dev 11
python source/measure.py select dev
python source/measure.py seal dev
python source/measure.py evaluate dev
python source/gate.py

python source/measure.py select test
python source/measure.py seal test
python source/measure.py evaluate test
for s in 11 29 47; do
    python source/validate_native.py dev "$s" extreme
    python source/validate_native.py test "$s" panel
    python source/validate_native.py test "$s" extreme
    python source/validate_coalitions.py test "$s"
    python source/broad_replay.py test "$s"
done
python source/summarize_native.py
for split in dev test; do
    python source/analysis.py "$split"
    python source/verify_joint_metrics.py "$split"
    python source/cached_cost.py "$split"
    python source/cross_nonadditivity.py "$split"
done
python source/singleton_serving.py
python source/wall_clock.py
python source/secondary_stats.py
python source/plot_results.py
python source/check_archive.py
```

H1_WORKERS sets the maximum number of simultaneous single-thread panel workers (default eight). Replay cache files are read-only in the serving paths. Each predictor stores approximately 121 MB of reusable factual memory states. The development and release logic reuses numerical assets rather than initiating any model training.

## Result index

| Object | File or directory |
|---|---|
| Structural universe, strata, age, exact path counts, path-length distributions | [Full census](FULL_HISTORY_CENSUS.md) |
| Cutoffs and workload | [Premeasurement protocol](RESEARCH_QUESTION.md) |
| Trainable parameter and fitted-geometry provenance | [Checkpoints](CHECKPOINT_MANIFEST.json) and [prior AGOP](../tgn_feature_explainer_fex4/AGOP_EXPLAINER.md) |
| Query IDs, donor IDs and structural costs | [Queries](tables/queries.csv), [donors](tables/donors.csv) |
| Independent held-out release and scoring barrier | [Release](locks/release.json), [sealed scores](locks/test_seals.json) |
| Exact signed group effects and all method predictions | [Group table](tables/test_groups.csv) |
| Separate within-event and between-event terms | [Component interventions](tables/test_cross_components.csv) |
| Selection and functional thresholds | [Selections](tables/test_selection.csv), [query-cluster intervals](tables/test_secondary_intervals.csv) |
| Numerical checks and censused extremes | [Independent validation](NUMERICAL_VALIDATION.md) |
| Measured figures and scripts | [Figures](figures/), [source](source/) |
