# Reproducing P6-B

Run on the qualified research worktree with its original checkpoint binaries, datasets, replay snapshots and pinned native TGAT environment. The four binaries, asset fingerprints and interpreter versions are listed in the manifest. The release uses SHAP 0.47.2 and NumPy 2.2.6. For a clean experiment use a new copy of this directory alongside the other experiment directories, retaining the locked manifests. The stage runner resumes completed per-context units. Archive existing measurements before requesting a new timing run. [Predictors](locks/models.json) · [Native environment and dependencies](../project_p5_large_scale_feature_benchmark/REPRODUCE.md) · [Protocol](BENCHMARK_PROTOCOL.md)

From the P6-B directory, initialize the numerical gates and reproduce the author-host example with its dedicated existing environment. The host environment and checkpoint are distinct from the common benchmark. `source/common_b.py` is the original enrollment procedure. Use the saved lock files for an exact rerun. Enrollment includes measured construction times, so rerunning it creates a different file fingerprint even when addresses agree.

```bash
./run.sh ../project_p6_retained_state_search/source/check6.py --check
./run.sh source/qual_b.py
./run.sh source/quality_b.py
S4_PYTHON=/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/.venv-native/bin/python ./run.sh source/original_examples.py shap
B_WORKERS=16 ./run.sh source/run_b.py core,medium
B_WORKERS=16 ./run.sh source/run_b.py owen,high,paths,greedy
B_WORKERS=8 ./run.sh source/run_b.py core,owen fresh
./run.sh source/ig_b.py
./run.sh source/panel_b.py acquire
./run.sh source/panel_b.py finish
./run.sh source/clocks_b.py main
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

If the author solver cache is missing, install the pinned published components with the FEX4 setup script. The original-host example reads the native author checkout and its already trained host checkpoint. Environment variables `S4_PYTHON`, `FEX4_PUBLISHED_CACHE` and `P_SOTA_ARCHIVE` allow equivalent local installations. [Pinned author setup](../tgn_feature_explainer_fex4/source/setup_published.sh)

## Reading a measurement

Find the query, seed, width and method in `tables/settings.csv`. Under `runs/{main,fresh}/DATASET_QUERY_SEED_WIDTH/STAGE/`, `selections.json` contains the ordered subset indices keyed by method and k, `scores.npz` contains aligned credits and `traces.json` contains selection provenance. For an archived mask the trace points to the immutable P6 release. The metric row's `index` gives the corresponding rows of `keep` and `remove` in `native.npz`. Read `events[cols[i]//172]`, `cols[i]%172`, `x[cols[i]]` and `refs[:,cols[i]]` for the native address, value and replacements. The stored reference array contains the fitting bank followed by eight evaluation vectors. Verification column order indexes rows 0, 1, 2, 25 through 32. Preserved exact outcomes permit independent recomputation of all reported metrics. [Decoded explanation](examples/historical.json)

To decode any completed retrospective result, run the following command.

```bash
./run.sh source/show_explanation.py main wiki 136842 11 1152 8 P6
```

The archived numerical mask is a continuous optimization variable. Its final top-k and native held-out outcomes are stored separately. A greedy, recency or random inclusion supplies a choice without an additive credit. Common wrappers store their factual derivative credits. Read the corresponding unwrapped score file to recover their initializer's attribution.

## Statistical and timing outputs

`*_table_A.csv` and `*_table_B.csv` give per-width and per-k outcomes. `*_table_C.csv` records complete-coverage Pareto ranks by track. `*_table_D.csv` and `*_table_E.csv` give method status and paired effects. `regimes_by_width_budget.csv` reports realized coverage for every resource ceiling. A method's credits are charged to each standalone explanation even when computing a single credit vector serves four sizes. `attempts.csv` records expenditures on unfinished solves. The cold timing experiment uses an independent process and the shared on-disk prefix cache; its first response includes interpreter and model initialization. The study tables distinguish actual online service, measured preparation charged in full, and amortization.

Stored figure PDFs and PNGs share numbers 01–20. Running the renderer reads the recorded outcomes and the exact-game tables. [Benchmark report](REPORT.md)
