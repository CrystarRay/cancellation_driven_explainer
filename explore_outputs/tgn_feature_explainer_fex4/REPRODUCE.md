# Reproduction

Use the repository checkout with the native Wikipedia dataset, original Final1985 checkpoints, FEX1 fitting gradients and reference, FEX2 raw geometry, and FEX3 validated development replay snapshots. The experiment reads these artifacts in place. Exact SHA-256 fingerprints for the core scorer, geometries, method and roster are saved in final_lock.json. Each contexts/seed*/qualification.json records checkpoint and parameter hashes. Normal evaluation reads cached contexts, and source/agop.py --fresh supports fresh native replay from the existing data.

From this experiment directory, run the following with the existing TemGX Python. Use a clean copy of the FEX4 output directory to repeat generation from scratch while preserving the original measurement and lock files. Leave the earlier experiments in their repository locations.

```bash
export PYTHON_BIN=/home/chenruizhang/.conda/envs/TemGX/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
bash source/setup_published.sh
"$PYTHON_BIN" source/contexts.py prepare
"$PYTHON_BIN" source/validate_contexts.py
bash agop/reproduce.sh
for seed in 11 29 47; do "$PYTHON_BIN" source/harness.py dev select "$seed"; done
for seed in 11 29 47; do "$PYTHON_BIN" source/harness.py dev measure "$seed"; done
"$PYTHON_BIN" source/validate_results.py dev
"$PYTHON_BIN" source/register.py
for seed in 11 29 47; do "$PYTHON_BIN" source/contexts.py extract "$seed"; done
"$PYTHON_BIN" source/validate_contexts.py --qualification
bash source/benchmark.sh
for seed in 11 29 47; do
    "$PYTHON_BIN" source/accuracy.py dev "$seed"
    "$PYTHON_BIN" source/accuracy.py test "$seed"
done
"$PYTHON_BIN" source/accuracy.py summarize
"$PYTHON_BIN" source/cross_batch.py
"$PYTHON_BIN" source/summarize.py
```

To explain one native prediction and print signed raw event–feature scores:

```bash
"$PYTHON_BIN" source/agop.py 135462 --seed 11 --k 8 --fresh
```

The 36 main selection locks, complete score arrays and intervention logits live under runs/test. Reconstruction and independent native-feature-substitution checks are in contexts and audit. The exact coalition games, development sampling checks and statistical comparisons have separate cost and scope. The research log records the development decision and test release order.

To regenerate the sampling, direct-replay and computational-cost checks after the core benchmark, use:

```bash
"$PYTHON_BIN" source/qualify_published.py restricted
for seed in 11 29 47; do "$PYTHON_BIN" source/qualify_published.py doubled --seed "$seed"; done
"$PYTHON_BIN" source/spotcheck_replay.py
for method in agop_secant v1 midpoint ig16 gradinput ablation temporal_owen kernelshap; do
    "$PYTHON_BIN" source/resource_audit.py "$method" > "tables/rss-$method.json"
done
"$PYTHON_BIN" source/report_tables.py
"$PYTHON_BIN" source/agop.py 135462 --seed 11 --k 8 --fresh > agop/heldout_example_q135462.json
"$PYTHON_BIN" source/check_artifact.py
```

For the two-commit supplement, keep the registered cross_batch/protocol.json in the fresh copy. Raw timing and process memory vary with host load; the equality checks apply to model values and feature selections. Prior experiments are referenced by relative paths in this checkout. The dataset/checkpoint locations used by the native loaders must be mounted as in their original manifests.
