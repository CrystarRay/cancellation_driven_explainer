# Exact joint feature interventions

Each query operates on a fixed chronological history. Replacing several raw edge-feature coordinates changes one archived raw row per donor. Each use of that event in a selected message or a recursive temporal-attention slot reads the same changed row. Query time, event identity, timestamps, mask, last-message selection and all other features retain their observed values. The published benchmark preserves the two endpoint roles, the original batch size of 200 and each split's terminal partial batch. It measures the signed link-logit difference between the factual and simultaneously edited computations. [Definitions](JOINT_EFFECT_DEFINITION.md) · [Frozen checkpoint identities](CHECKPOINT_MANIFEST.json)

## Native execution and exact reuse

A single chronological replay per checkpoint stores every committed recipient memory, plus an initial zero row. Every update record identifies the last committed recipient state, the last committed partner state, the selected positive event ID and its timestamp. Both parents come from the pre-commit memory. A donor first enters the GRU only when its event is selected for that recipient by the native aggregator. Forwarding a previously committed memory between groups without updating it creates no new record. Within a pending batch an event can already be visible to readout while its message has yet to update memory. [Source](source/native_h1.py)

For a given query the algorithm walks backward from all native 2-hop recent-10 attention memory slots. It intersects those ancestors with the descendants of all queried donors. Each changed state is then replayed in chronological order using the actual learned GRU cell. Fixed predecessor values are loaded from the immutable factual table. For a changed predecessor, its recomputed difference is added to its factual state. Every separate donor occurrence in attention receives the changed feature values. Final readout uses the model's original attention modules and link-logit decoder. Structural reachability governs every reuse decision. No tolerance-based truncation, depth cutoff or stopped gradient enters the functional reference.

Induction over native commits establishes the reuse rule. Any state outside a donor's descendants has the same inputs in both histories. Any state outside the query's ancestors cannot enter its logit. At each remaining state the evaluated cell receives both counterfactual parents and its declared raw event features. The same induction over the two fixed attention levels yields the simultaneously edited logit. Floating-point order can differ between full mutable and compact batched execution. Factual parity, full mutable perturbations, directional derivatives, and batched-versus-serial effects quantify this difference. Structural pruning does not assume linearized memory dynamics, small effects, or additive features.

The callable accepts event-major float64 inputs of shape (draws, 172 × donors), including multiple edited donors. Separate draws share factual records and routing but maintain independent recurrent states. Gradients use the same GRU and readout graph. The materialization cost for exact batched inference is proportional to the affected update count multiplied by the number of rows in the batch, with cached factual storage shared. The PyTorch backward path additionally keeps differentiable intermediate states. These memory costs can limit a large coalition workload. No exhaustive gradients were taken for the broad sentinel histories.

## Numerical and cost checks

The cache has 88,235 committed states over 635 native groups for each checkpoint, using 121,412,864 bytes per seed including its file header and initial zero state. The complete 3-seed cache required 364,238,592 bytes. Chronological replay took 2.09–2.43 seconds per seed. Including loading, scheduling and state materialization, preparation took 3.74–4.39 seconds per seed on this host, followed by hashing. The observed preparation-process peak RSS was 1.23–1.25 GiB. All seed caches are created once and support any eligible query within the native history. [Measured cache costs and SHA-256 digests](tables/native_cache_cost.csv)

For the first development target's four enrolled donors, full mutable native evaluation matched the compact program at the observed row, fitting reference, midpoint, and positive and negative directional perturbations. Maximum absolute discrepancy was 1.78e−15 logits. The original stateful message builder and updater took 1.25 seconds from a cached prefix for one four-donor midpoint covering 315 commits. The compact four-donor program recomputed 41 relevant rows over 34 commits. Two warm compact forwards, one edited input and one factual row, took 0.0195 seconds in a separate measurement. The prefix and immutable cache have different startup costs. These isolated timings cannot be interpreted as a whole-workload speedup. [Full native replay measurements](audit/panel_dev_11.csv) · [Development compact replay and gradient profile](tables/development_native_profile.csv) · [Independent checks](NUMERICAL_VALIDATION.md)

## Random draws from the deepest decile

The main explainer panels include feasible narrow dependency cones. A separate registration sampled one event uniformly from each evaluated query's full recurrent-only population at or above its 90th percentile of minimum depth. The draw excluded the already enrolled and separately audited extreme events. It used no cost screen. We replaced the two raw columns farthest from the fitting reference on the drawn donor and the farthest column on the query's direct-readout donor. This input-dependent coordinate choice increases perturbation size, and the eight enumerated masks concern these three addresses only. No attribution score or observed model effect entered enrollment. [Supplementary registration](locks/broad_replay.json) · [Raw replay routine](source/broad_replay.py)

| Confirmation query | Deep event | Minimum–maximum GRU depth | Recomputed GRU states | Maximum absolute deep singleton across two columns and seeds | Maximum absolute within-deep interaction | Maximum absolute deep/direct interaction |
|---:|---:|---:|---:|---:|---:|---:|
| 142071 | 14167 | 29–164 | 4,732 | 0.0000787 | 0.00000202 | 0.00000330 |
| 146466 | 30566 | 37–54 | 149 | 0.00912 | 0.00164 | 0.0000960 |
| 150855 | 107201 | 37–70 | 147 | 0.00000000760 | 0.00000000121 | 0.0000000000886 |
| 155254 | 94943 | 25–101 | 1,560 | 0.000000204 | 0.00000000959 | 0.00000000117 |

Twelve of the 24 measured deep singletons exceeded 1e−6 logits. Two of 12 within-deep pairs exceeded the registered combined absolute and relative interaction criterion, both on q146466, in seeds 29 and 47. Two cross-depth pairs exceeded the absolute floor alone. None of the 24 met the combined criterion. Mean absolute cross-depth interaction was 4.20e−6 logits (query-cluster 95% interval 2.20e−10 to 1.21e−5). Mean signed cross-depth interaction was +3.84e−6 (−4.69e−7 to +1.20e−5). These paired intervals resample the four graph queries with all associated seeds and addresses. Their limited scope includes one direct donor per query and no random between-dataset variation. [All signed interactions](tables/broad_pair_interactions.csv) · [Clustered summaries](tables/broad_cluster_intervals.csv)

All 12 seed/query games finished below the prespecified 180-second warm budget. Eight exact groups took a median 0.427 seconds when evaluated serially and 0.217 seconds in batches of four. Total warm elapsed worker time across the games was 7.19 versus 3.88 seconds. The largest serial/batched discrepancy was 7.33e−15 logits and the maximum original native/compact factual discrepancy was 6.22e−15. These times exclude the shared state-cache build, graph construction and warm-up. The first target loaded at each seed took 1.87–1.94 seconds to construct including cold setup; use the per-seed recorded build times when charging individual games. The cost reduction follows from ordinary batching of exact interventions. All truth values are measured, including near-zero values. [Seed 11 costs](tables/broad_cost_test_11.csv) · [Seed 29 costs](tables/broad_cost_test_29.csv) · [Seed 47 costs](tables/broad_cost_test_47.csv)

## Reproduction

From the H1 output directory in the TemGX environment, prepare immutable states with one invocation per checkpoint, after native data and the inherited repaired-mask checkpoint files are available.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 11 29 47; do
    python source/native_h1.py "$seed"
done
python source/profile_native.py
```

The constructor reads tables/queries.csv. It checks the checkpoint's learned-weight hash, rebuilt factual logits, the selected event IDs and their structural reachability. Raw effects and serial/array measurements for the primary workload are generated with the shared benchmark evaluator. For the supplementary deep draws the independent lock precedes evaluation. Perform the registration step only in a fresh replication, leaving archived locks intact.

```bash
python source/broad_replay.py register
python source/broad_replay.py dev 11
# After the main development decision and confirmation release
for seed in 11 29 47; do
    python source/broad_replay.py test "$seed"
done
python source/summarize_native.py
```
