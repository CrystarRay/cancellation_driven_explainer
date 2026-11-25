# ReLoSwap

ReLoSwap (Reference-Local Swap Search) is the presentation name for the frozen selector released as P6. The public Python class retains its experimental identifier, `TemporalFeatureExplainerP6`.

- [Selection and native proposal acceptance](source/search6.py)
- [Signed subset initialization](../sota_feature_explainer_research/source/selection_p.py)
- [Public Python API](source/api6.py) and [registered-query CLI](source/explainer6.py)
- [Frozen settings and source digests](locks/freeze.json)
- [Algorithm and model-call accounting](ALGORITHM.md)
- [Verified Reddit example, query 583726](examples/reddit_gain.json)
- [Cross-model experimental figures](../../research_figures/p6_experiments/FIGURE_INDEX.md)

## Native execution

The archived public adapter supports Wikipedia TGN and Reddit TGAT. Running it requires the qualified research environment with native models, original event features, historical replay assets, third-party model code and the prior-stage files identified in the [reproduction guide](REPRODUCE.md). This source release includes the frozen implementation, fitting and query manifests, checkpoint identities and example outputs. A source checkout alone is insufficient for live inference.

In that environment, run the following from this directory to explain the example query. The CLI writes to a new output path.

```sh
./run.sh source/explainer6.py reddit 583726 --seed 0 -k 8 -d 1152 --out /tmp/reloswap_583726.json
```

## Published project materials

The figures can be regenerated on a CPU from stored measurements. The main cross-model study uses a different cohort from the earlier P6-B retrospective comparison. Each study has its own tables and native verification records.

| Material | Entry point |
|---|---|
| Frozen method, ablations and initial confirmation | [P6 report](REPORT.md) |
| Full baseline benchmark on the original confirmation cohort | [P6-B report](../project_p6b_full_sota_benchmark/REPORT.md) |
| Fresh cross-model benchmark and supplemental UCI evaluation | [Cross-model report](../final_cross_model_historical_feature_explainer/report/report.pdf) |
| Final presentation and speaker notes | [Slides](../final_cross_model_historical_feature_explainer/slides/presentation.pdf) · [Script](../final_cross_model_historical_feature_explainer/slides/speaker_script.md) |
| Earlier two-model class-project package | [Summary and reproducibility guide](../final_historical_feature_explainer/reproducibility/README.md) |
| ReLoSwap presentation figures | [PNG and PDF downloads](../../research_figures/p6_experiments/FIGURE_INDEX.md) |

The Git release includes native numerical outputs, selected masks, reference and checkpoint manifests, source code, reports and reproducibility materials from Project P through P6-B and both final project packages. Reusable supporting code and qualification records are included from FEX3, FEX4, H0 and H1. Model weights, bulk archives and individual uncompressed files above 10 MiB stay local. The [local-file inventory](LOCAL_ONLY_FILES.json) gives the exact paths, sizes, hashes and compressed ledger equivalents. The original historical release checksums describe the full research workspace including external assets.

To restore the three original CSV ledgers for scripts that open them by exact filename, run from the **repository root**:

```sh
gzip -dk explore_outputs/final_cross_model_historical_feature_explainer/tables/measurements.csv.gz
gzip -dk explore_outputs/project_p6b_full_sota_benchmark/tables/settings.csv.gz
gzip -dk explore_outputs/project_p5_large_scale_feature_benchmark/tables/all_measurements.csv.gz
```

To regenerate the plots from native outputs, run `python research_figures/p6_experiments/extract.py` followed by `python research_figures/p6_experiments/plot.py`. The extraction uses saved model outputs and does not load predictor weights.
