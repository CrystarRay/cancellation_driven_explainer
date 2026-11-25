# Reproduce the cross-model evaluation

Run in the directory containing this file. The released PDFs and the tables are usable without model weights. The original measurement ledger, model outputs and selection masks are in `runs/`. The archived results and new cohorts are distinct.

## Rebuild from the saved measurements

Use Python 3.10 or later, NumPy, pandas and Matplotlib. The original interpreter and library versions are in `configs/environment.json`. Set `S4_PYTHON` to a compatible interpreter when using the shell helpers. This path replays the **analysis** of stored native worlds.

```bash
sha256sum --quiet --check SHA256SUMS
./source/rebuild.sh
```

The PDF step uses pdfLaTeX and BibTeX, geometry, Latin Modern, AMS, graphicx, hyperref and booktabs, with Poppler for the final page checks. Use `PATH="$(cat /tmp/p6final-tex-location)/.TinyTeX/bin/x86_64-linux:$PATH"` on the original host if TeX Live is outside PATH. PDF producers can change date metadata on a rebuild. Conceptual figures, the historical pruning plot and the verified historical table extracts are included in `archive/verified_prior/`. Data-only rebuilding can run outside the original worktree.

## Run one live explanation

Use the original repository layout, the frozen releases and their qualified native environment. Import `HistoricalFeatureExplainer` from `source/interface.py`. The initialized host can explain further enrolled links without reloading the checkpoint.

```bash
./run.sh source/interface.py wiki TGN 11 134346 1152 8
```

Look up an enrolled query and width for another dataset in `configs/{wiki,reddit,uci}_cohort.json`. Returned timestamps are native relative seconds; UCI's CSV also preserves Unix seconds and original message row IDs. The first attribution reference is the fitting mean. The other two fitting values and eight withheld values follow in the returned manifest order.

## Native resources

Checkpoints and SHA-256 digests are in `tables/predictors.csv`. `configs/input_hashes.json` covers the actual input arrays. The two newly trained UCI checkpoints, exact CollegeMsg source archive, original IDs and standardized input arrays travel in `assets/`. Wikipedia Final1985 weights, raw-data TGAT and Reddit TGN weights, and large Wikipedia/Reddit arrays remain at their listed external paths on this machine. The source tree by itself does not supply those external binaries. Preserve that layout or mount equivalent verified inputs. The new host accepts `XMODEL_QIEA` for the QIEA-TGX checkout and `XMODEL_TGN_VENDOR` for the external tgnnexplainer directory. Earlier unchanged replay modules may also require their original asset paths. The earlier final package documents these references and native bootstrapping in its reproducibility README. See [JODIE inputs](https://snap.stanford.edu/jodie/) and [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html).

For provenance, `archive/` preserves P through P5 as split gzip tar volumes; P6 and P6-B already have a complete immutable evidence archive in the sibling final package. Entries give fingerprints for both. To restore a stage elsewhere, concatenate its numbered volumes in lexical order and pass the stream to `tar -xz -C DEST`. Every original experiment directory remains in place.

## Computational rerun

Use a separate worktree/output copy for experimental reruns. The benchmark skips complete native job folders identified by `completed.json`. The commands below assume a compatible native CPU environment with the packages in the environment manifest, plus the prior native SHAP installation. No new training is needed with the shipped UCI weights. The original bounded training commands in an isolated copy are `./run.sh source/models.py TGN` and `./run.sh source/models.py TGAT`. The data builder `./run.sh source/data.py` uses the compressed CollegeMsg source. Use the locked cohort manifests for exact replication. For reconstruction the enrollment command is `./run.sh source/enroll.py wiki` (similarly reddit and uci); verify cohort hashes and row IDs before inference.

```bash
./run.sh source/audit.py
for spec in "wiki TGN 11" "wiki TGN 29" "wiki TGN 47" "wiki TGAT 0" "reddit TGN 0" "reddit TGAT 0" "uci TGN 7821" "uci TGAT 7821"; do
    read -r ds model seed <<< "$spec"
    ./run.sh source/qualify.py "$ds" "$model" "$seed"
    ./run.sh source/service.py "$ds" "$model" "$seed"
    ./run.sh source/validate_examples.py "$ds" "$model" "$seed"
done
./run.sh source/native_extra.py uci
./run.sh source/native_extra.py reddit
for spec in "wiki TGN 11" "wiki TGAT 0" "reddit TGN 0" "reddit TGAT 0" "uci TGN 7821" "uci TGAT 7821"; do
    read -r ds model seed <<< "$spec"
    ./run.sh source/small.py "$ds" "$model" "$seed"
done
./launch.sh low 4
./launch.sh singleton 4
./launch.sh cost 4
./launch.sh high 4
./launch.sh completion 4
./run.sh source/clock_process.py
```

The final numeric argument is the deterministic data-worker count per snapshot. For sequential execution across snapshots use `./run.sh source/benchmark.py DATASET MODEL SEED PHASE WORKERS`. Workers do not choose methods, cohorts or budgets. Selection finishes before withheld donors are attached. Runtime will vary across machines and loads.

## Reading individual records

A path `runs/PHASE/DATASET_MODEL_SEED_QUERY_D` contains `selections.json`, `credits.npz`, `traces.json`, `attempts.json`, `native.npz` and `metrics.csv`. Resolve a selected position i to c = cols[i], event = events[c // input_channels], feature = c % input_channels. The full-row x[c] and refs[:,c] are the direct model-input values. The retained/removal arrays use the record's `index` and the eleven references numbered 0, 1, 2, 25 through 32 in the full bank. Archive identifier 0 means a single pretrained snapshot; it is not a claim about its original RNG seed. Per-world model outputs are the fidelity source of truth. Equivalent masks can share verification arrays within a job, while every standalone method is charged all 22 logical verification worlds. A missing attribution for greedy or random has no invented sign. The sampled permutation estimator and the published author solver are separate methods.

The initial two-link 2,048-world pilot under `runs/cost` is preserved but excluded from the joint analysis to avoid double-counting. `runs/expanded` contains the full 2,048-world attempts; `high` is the separate fixed two-link high-cost reference. `completion` is a labeled supplemental expansion after the original primary comparisons. It uses identical author sampling over the full grid and extends high-cap forward greedy on UCI. Data-dependent results never change the frozen P6 selector.

Additional checks and service profiles:

```bash
./run.sh source/design_checks.py
./run.sh source/clocks_baselines.py
./run.sh source/profile_tables.py
for ds in wiki reddit uci; do ./run.sh source/verify_enrollment.py "$ds"; done
```

The isolated baseline profiles use one fresh operating-system process per method and setting, the first four locked links, k=4 and the smallest candidate width. `tables/baseline_serving.csv` separates first-query process latency, subsequent-query times, four-query amortization, model preparation and process peak memory. They complement the largest-width P6 profiles. Startup variability means these clocks and the main multiworker online measurements are separate experiments.

After publishing the tables, run `./run.sh source/finish.py` **before** compiling the PDFs. This writes the extended Owen comparison and final audit from the complete ledger. `./run.sh source/functional_audit.py` reproduces the empirical singleton-signal distributions without loading any predictor. For a clean one-command rebuild of the final data analysis and documents, use `./source/rebuild.sh`.

The exact vendor and prefix-replay Python files are fingerprinted in `configs/native_source_hashes.json`. Recompute that inventory with `./run.sh source/native_inventory.py` after restoring the external native stack. The classroom ZIP contains the paper, editable slides, speaker script, figures and presentation tables. The full run ledger is in the project directory.
