# Reproducing the project

The final paper and slides can be rebuilt from the saved measurements on a CPU without loading either graph model. Running a live explanation requires the original checkpoints, native data and replay code. Both paths are documented below.

## Rebuild the paper from the evidence archive

Start in the final package directory, the one containing `report`, `slides` and `code`. The analysis was tested with Python 3.10, NumPy 2.2.6, pandas 2.3.3 and Matplotlib 3.10.9. The document build uses TeX Live with pdfLaTeX, BibTeX, Latin Modern, geometry, AMS math/fonts, graphicx, booktabs, hyperref and xcolor. The final check uses Poppler's `pdftotext`. Install the three Python dependencies in a virtual environment or use the qualified TemGX interpreter.

```bash
python3 -m venv .analysis-env
.analysis-env/bin/python -m pip install -r reproducibility/analysis-requirements.txt
analysis_python=.analysis-env/bin/python
evidence_dir=$(mktemp -d)
sha256sum --check SHA256SUMS
tar -xzf reproducibility/evidence.tar.gz -C "$evidence_dir"
(cd "$evidence_dir/project_p6b_full_sota_benchmark" && sha256sum --quiet -c locks/files.sha256)
"$analysis_python" code/verify_evidence.py --source "$evidence_dir"
"$analysis_python" code/figures.py
./code/build_pdf.sh
"$analysis_python" code/check_release.py --source "$evidence_dir"
```

The content checksum applies to the distributed files before rebuilding. TeX and Matplotlib can write different PDF creation times; calculations and tabular data are deterministic on the recorded stack. The shipped PDFs open directly without an analysis environment. In the original worktree, both Python checkers also accept their default source, the existing sibling experiment directories.

## What the archive contains

| Material | Location |
|---|---|
| Full P6 and P6-B releases, configs, logs, raw arrays, selection records and source | `evidence.tar.gz` |
| Frozen callable, CLI and search policy implementation | `../code/frozen_p6/{api6,explainer6,search6}.py` and original-layout source in archive |
| Exact release identifiers and selector policy | `manifests/p6/{freeze,release,final}.json` |
| P6-B protocol, cohort IDs, ordered pools and donor IDs | `manifests/p6b/`, `upstream/BENCHMARK_PROTOCOL.md` |
| Predictor fingerprints, native model settings, package versions and dataset files | `manifests/p6b/models.json`, `manifests/native_assets.json`, `manifests/native_environment.json` |
| Real returned addresses, signed credits, fitting and withheld replacements, native outcomes and example trace | `examples/complete_native_explanation.json` |
| Structural and functional context from earlier projects | `history/` |
| Baseline availability and qualification for every variant | `../tables/{wiki,reddit}_table_D.csv` and archive `tables/attempts.csv` |
| Per-setting runtime / memory, cold clocks and complete paired statistics | P6-B `tables/settings.csv`, `tables/*isolated_clocks.csv`, `tables/paired.csv` |

In an extracted P6-B run, `runs/{main,fresh}/DATASET_QUERY_SEED_WIDTH/STAGE/metrics.csv` gives a tag and native array row for each method and feature budget. Read `selections.json[tag]` for indices into `native.npz:cols`, and `scores.npz[tag]` for credits where defined. For candidate index i, the event is `events[cols[i] // 172]`, coordinate is `cols[i] % 172`, and factual value is `x[cols[i]]`. The 11 columns of each keep/remove row correspond to reference rows 0, 1, 2, 25 through 32. The verification ledger indexes identical masks once within a stage when possible. The standalone count charges the full logical job. Per-method score semantics are documented in the original SOTA reproduction guide inside the archive.

`tables/retrospective.csv` in the final package aggregates all completed main settings per method, including partial extensions. Check `settings` and `links` before comparing rows. The paper's main table has full coverage throughout. Figure 4 restricts the plotted frontier to complete search methods and the two displayed objectives. `by_width.csv` retains width, `prospective.csv` holds only the small fresh cohort, and `pruning.csv` holds only earlier pruning observations. Monetary costs and hardware-independent speedups cannot be inferred from the timing ledger.

## Native replay on the qualified worktree

Use the full research checkout with the P/P2/P3/P4/P5, FEX, S4 and H0/H1 dependency directories in their original sibling layout. The source mirror in this package is for inspection. Run the callable from the original-layout P6 tree. The native host used Python 3.10.20 and PyTorch 2.5.1+cu124. The runners use the existing TemGX environment by default. `S4_PYTHON` can specify an equivalent interpreter. The compiled research summaries and examples carry the original source and checkpoint hashes because the recorded repository revision alone does not identify the local research releases.

The dataset manifest lists six data files and four predictor checkpoints with SHA-256 fingerprints. All ten were readable on the finalization host. These binaries and the H1 prefix snapshots are external to the portable evidence archive. The original author-host example additionally requires the pinned author checkout, its native environment and Wikipedia TGAT checkpoint. The common-game author function is from commit `509fdbff363c1023dc6ce54d43f97db0d4a20ac1`; the original-host example is from `0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d`. Resolve paths using the model manifest and the P5/P6 environment guides on a different host. Clean-room native execution requires obtaining those assets. The offline paper build above is independent of them.

From the repository root, the frozen CLI verifies a real Wikipedia example. Use a new output path for each invocation.

```bash
cd explore_outputs/project_p6_retained_state_search
./run.sh source/check6.py --check
example_dir=$(mktemp -d)
./run.sh source/explainer6.py wiki 136842 --seed 11 -k 8 -d 1152 --out "$example_dir/wiki.json"
```

The corresponding callable is `from api6 import TemporalFeatureExplainerP6` with `source` on the Python import path. Pass `dataset='wiki', seed=11, feature_budget=8, candidate_width=1152, compute_budget=19` (constructor defined in `explainer6.py`, public adapter in `api6.py`); then call `.explain(136842)`. The optimization ceiling is 19, and the selected release uses 18 worlds in each reported setting.

To repeat the full P6-B baseline protocol on the qualified worktree, use a new sibling directory. These commands are for native reproduction and can require substantial compute. Finalization used the archived results. Copying the enrollment census retains the original target selection. Copying the original documentation supplies the baseline references used by the final contract checker.

```bash
# Start at the repository root.
cd explore_outputs
benchmark=project_p6b_full_sota_benchmark
replica=$(mktemp -d "$PWD/p6b_replica.XXXXXX")
cp -r "$benchmark/source" "$benchmark/locks" "$benchmark/census" "$benchmark/examples" "$replica/"
cp "$benchmark"/*.md "$benchmark/run.sh" "$replica/"
mkdir -p "$replica"/{tables,figures,logs,runs}
cd "$replica"
./run.sh ../project_p6_retained_state_search/source/check6.py --check
./run.sh source/qual_b.py
./run.sh source/quality_b.py
S4_PYTHON=/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/.venv-native/bin/python ./run.sh source/original_examples.py shap
B_WORKERS=16 ./run.sh source/run_b.py core,medium
B_WORKERS=16 ./run.sh source/run_b.py owen,high,paths,greedy
B_WORKERS=8 ./run.sh source/run_b.py core,owen fresh
./run.sh source/ig_b.py
./run.sh source/clocks_b.py main
./run.sh source/panel_b.py acquire
./run.sh source/panel_b.py finish
./run.sh source/clocks_b.py cold
./run.sh source/cold_extra_b.py
./run.sh source/cold_verify_b.py
./run.sh source/analyze_b.py
./run.sh source/details_b.py
./run.sh source/multiplicity_b.py
./run.sh source/figures_b.py
./run.sh source/report_b.py
./run.sh source/check_b.py
```

The original immutable inventory checks the delivered runs. Timings, memory high-water marks and hashes of files containing host-dependent quantities can differ in a native replica. For the published numerical comparison, use the original cohort associations and evaluate any differences in logit units at the appropriate model precision.
