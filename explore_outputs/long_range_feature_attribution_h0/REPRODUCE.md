# Reproducing H0

The archived research package includes 40 single-donor structural records, 11 development and 96 held-out scored games, the native contexts, signed scores, numerical interventions, and selection hashes. Use the Python environment with PyTorch float64 CPU kernels used by FEX3/FEX4 and keep the earlier experiment directories in their original positions. The original native model implementation and checkpoint paths are in the checkpoint manifest. FEX4's adapter verifies the author-source hash and requires SHAP 0.47.2. Its setup script can restore that dependency cache. [Checkpoints](CHECKPOINT_MANIFEST.json) · [Author solver setup](../tgn_feature_explainer_fex4/source/setup_published.sh)

## Check the archived result

From this experiment directory, use these commands with the TemGX environment activated. The first command checks checkpoint and replay-cache SHA-256 values, the development-release manifest, each ranking seal, and factual logits. The second recomputes accuracy, sparse metrics, and the main paired intervals from the sealed per-game arrays. The measured largest factual discrepancy across all 107 development and held-out games was 4.80e−14 logits.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python source/verify_archive.py
python source/verify_metrics.py
```

To regenerate numerical aggregates and plots from the same raw outcomes, run the following.

```bash
python source/analysis_h0.py dev
python source/analysis_h0.py test
python source/diagnostics.py
python source/plot_h0.py
```

## Full computational replication

Use a fresh sibling directory under the same explore_outputs tree to preserve the archived experiment. Copy the source directory, PROTOCOL.md and audit/registration.md. Create empty directories named audit, locks, contexts, traces, runs, tables, logs and figures. Earlier archived checkpoint loaders, model/data files, exclusion manifests, fitting data, and the pinned solver remain shared. The registration fixes the cohorts and tolerances before numerical outputs.

```bash
python source/depth_graph.py
python source/structure_audit.py
python source/path_examples.py
python source/independent_path.py
python source/native_h0.py cache 11 dev
python source/independent_native.py dev 11
python source/execute.py qualify dev --kind single
python source/execute.py qualify dev --kind two
python source/execute.py lockig
python source/execute.py select dev
python source/execute.py barrier dev
python source/execute.py measure dev
python source/audit_games.py dev 11
python source/execute.py release

for seed in 11 29 47; do
    python source/native_h0.py cache "$seed" test
done
python source/execute.py select test
python source/execute.py barrier test
python source/execute.py measure test
for seed in 11 29 47; do
    python source/independent_native.py test "$seed"
    python source/audit_games.py test "$seed" --pair-confirmed
    python source/state_tangent.py "$seed" test
done
python source/state_tangent.py 11 dev
python source/summarize_state_tangent.py
python source/check_two_event_native.py
python source/analysis_h0.py dev
python source/analysis_h0.py test
python source/diagnostics.py
python source/verify_metrics.py
python source/verify_archive.py
python source/plot_h0.py
```

The released method uses one-event pilot qualification first. In an independent replication check the development numerical tests before releasing the two-event extension and before confirmation. Timings, RSS and archive bytes containing timing metadata may vary on a different run. H0_WORKERS sets the number of single-thread worker processes in execute.py, with a default upper bound of 12. [Sampling rules and lookback](DEPENDENCY_DEPTH_AUDIT.md) · [Pilot thresholds](PROTOCOL.md)

## Reading the outputs

- cohort.csv holds query IDs, donor IDs, recipient and partner IDs, ages, path and depth summaries. traces contains actual readout/GRU path records. The candidate inventory includes connected donors before final sampling.
- Each runs/test/seedN/query/category directory contains scores.npz with seven signed vectors, observed raw features, the fitting reference and ordered donor event IDs. A two-event game preserves each event identity. rankings.json contains the deterministic coordinate permutations. In effects.npz, singleton is the fresh signed replacement vector, group_mask identifies the sparse intervention, and the two columns of group_logits are removal and retention logits. Dose responses, pair interventions and path-specific gradients are stored separately in the same file.
- The primary effect unit is a logit. test_paired_depth.csv gives paired target-cluster bootstrap intervals. test_by_seed.csv, test_by_query.csv, and test_depth.csv give seed, query and stratum summaries. test_cost.csv records forward rows, native batch evaluations, reverse operations, gradient rows and elapsed scoring seconds.
- audit contains independent stateful replay, six-cell complete coalition games and the alternative-reference tests. figures contains the seven measured plots. [Raw held-out games](runs/test/) · [Tables](tables/) · [Figures](figures/)
