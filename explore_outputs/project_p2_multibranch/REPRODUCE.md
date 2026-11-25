# Reproduce and use P2

From this directory, run a complete native explanation with the frozen configuration:

```bash
./run.sh source/explainer_p2.py wiki 140355 --seed 11 -k 8 --out /tmp/p2-wikipedia.json
./run.sh source/explainer_p2.py reddit 587619 -k 8 --out /tmp/p2-reddit.json
./run.sh source/check.py
```

In Python, with this directory's source folder on the import path:

```python
from explainer_p2 import TemporalFeatureExplainerP2

explainer = TemporalFeatureExplainerP2(dataset="wiki", seed=11, feature_budget=8)
result = explainer.explain(query_id=140355)
for field in result["selected_features"]:
    print(field["event_id"], field["feature_index"], field["factual"],
          field["signed_attribution"])
```

The optional history argument accepts a native manifest with the schema of one record in `locks/queries.json`. It specifies the dataset, query, endpoints, timestamp, batch, three distinct eligible event IDs, 72 original event-major column offsets, and earlier fitting/evaluation donor ID lists. New callers must use the declared feature distribution and validated native cut. The wrapper verifies event eligibility, time ordering and reference-bank separation. Reddit supports direct donors. Set `evaluate_unseen=False` to serve just the three optimization-reference verification results. A lower runtime budget than the frozen solver’s worst-case 28 selection worlds requires selecting a different algorithm. Verification is charged separately.

## Rerun the research tree

`./reproduce.sh /absolute/path/to/new-workspace` creates a fresh destination and runs the stages in order. It links the earlier experiment assets read-only by convention and writes P2 results in the new directory. The development stages must finish before constructing the combination/pruning release, and the freeze must exist before the confirmation benchmark. Timings depend on process concurrency and hardware. To recheck archived results without refitting or rerunning every comparator:

```bash
./run.sh source/analyze.py
./run.sh source/report.py
./run.sh source/figures.py
./run.sh source/check.py
```

The shared TemGX Python environment is the default. Set S4_PYTHON to a compatible interpreter if needed. Dependencies include NumPy, pandas, SciPy, PyTorch, Matplotlib and the previously qualified FEX4 SHAP 0.47.2 author-solver cache. Preserve the Project P, FEX and H1/H0 folders relative to this project, including the original native checkpoint and prefix-cache locations recorded in their manifests. P_QIEA points to the archived Reddit TGAT/data checkout. [Earlier environment documentation](../sota_feature_explainer_research/REPRODUCE.md) · [Actual checkpoint hashes](locks/models.json)

## Reading the evidence

- `runs/{dev,refine,combine,prune,test}/DATASET_QUERY_SEED/` stores per-method mask indices, search trajectories, signed arrays, numerical qualification and native predictions. Each native NPZ contains feature values, all reference vectors and source IDs, event IDs, column map, unique masks, factual logit, 11 keep logits and 11 removal logits per mask. Match rows to masks through `mask_index` in the metrics CSV. The first three native worlds correspond to fitting bank entries 0, 1 and 2. The last eight correspond to bank entries 25 through 32.
- `examples/` holds complete live explanations. The public response reports fitting-mean signed gradients separately from exact native group effects. In raw research traces from keep-only configurations, the internal sorting placeholder in the suppression field is zero; a removal measurement exists only when the same trace record also has removed_logits. Use the native NPZ or final result fields for actual suppression.
- `tables/test_by_query.csv`, `test_by_seed.csv`, `test_by_k.csv` and `paired_intervals.csv` report the registered endpoints. `matched_intervals.csv` is the supplemental exact-call diagnostic. `tables/archive.csv` maps contexts to output hashes. `locks/freeze.json` identifies the exact selector, cohort and reference rules.
- `figures/` contains 16 vector PDFs and 16 PNG counterparts, including pruning, interaction and failure cases. No checkpoint training is part of reproduction.
