# Running explanations and reproducing the study

From this experiment directory use the local TemGX Python environment with the repository data and prior experiment directories available. The native loader follows the Wikipedia dataset path in the inherited common.py and the checkpoint paths in the frozen manifest. SHA-256 checks cover all three Final1985 checkpoints and the fitting matrices. To preserve published artifacts, replay into a copy with the same sibling experiment directories. Eligibility uses the original inductive split and native 200-event batches.

For a new eligible positive target, use the native inference entry point. The example query below lies outside the FEX3 benchmark. It returns all signed cell scores and their real event IDs. For an existing measured explanation the second command returns a coordinate table along with actual singleton replacement effects. Zero-based coordinates are used throughout.

```bash
py=/home/chenruizhang/.conda/envs/TemGX/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" source/explain_native.py 136954 --seed 11 --level 2 --k 8
"$py" source/explain_query.py 135063 --seed 11 --level 2 --method v1 --k 8
```

To reconstruct the locked development and confirmation pipeline from scratch, use fresh output paths and the following sequence. run.py skips already completed cells. Attribution methods use fixed RNG keys for all coalition paths, reference perturbations and tie breaks. Measured wall times and bootstrap Monte Carlo endpoints can depend on the environment; timings in the candidate lock refer to the original run.

```bash
mkdir -p logs figures tables
"$py" source/model_data.py cohort
for seed in 11 29 47; do
    "$py" source/model_data.py dev "$seed"
    "$py" source/run.py dev base "$seed"
done
for seed in 11 29 47; do
    "$py" source/run.py dev v1 "$seed"
    "$py" source/subgame.py dev "$seed"
done
"$py" source/decide.py
for seed in 11 29 47; do "$py" source/model_data.py test "$seed"; done
bash source/confirm.sh
"$py" source/analyze.py
for seed in 11 29 47; do "$py" source/latency.py "$seed"; done
"$py" source/feature_example.py --method v1
for split in dev test; do
    "$py" source/audit.py "$split"
    "$py" source/audit.py "$split" --results base
    "$py" source/audit.py "$split" --results v1
    "$py" source/audit.py "$split" --subgame
done
"$py" source/audit.py decision
```

The hierarchy is runs/{split}/seed{seed}/{query}/{base,v1}/L{1,2}. scores.npz contains observed and reference raw vectors, original signed scores and stability perturbation scores where measured. selections.json maps flattened indices to explicit (event ID, column) pairs. lock.json fingerprints those arrays and selections before group outcomes. fidelity.csv contains all independently evaluated remove/retain logits. event_totals.csv compares per-event sums with exact corner contrasts. cost.csv and completed.json record counts and timing. Under subgames/ each q-file retains the selected eight addresses, original-order 256-value native logit truth table and signed candidate/reference allocations. Paired tables express sufficiency as comparator error minus candidate error, so positive favors V1.

Original development screening timings were incremental for methods sharing gradients. tables/overall.csv adds back the shared backward cost. These are empirical outputs rather than runtime guarantees. The separately qualified inference and replay examples are described in FEATURE_ATTRIBUTION.md.

Use `--method midpoint` with explain_native.py for the inexpensive uncorrected baseline. Its signed event totals are sums of the estimated coordinate scores. The default `--method v1` enforces exact measured totals.
