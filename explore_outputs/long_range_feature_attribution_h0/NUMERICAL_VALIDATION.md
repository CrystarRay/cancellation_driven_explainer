# Independent numerical validation

**The compact feature-intervention computation reproduced stateful native replay on the registered audit cases.** A separate program rebuilt the dependency counts from the original interaction stream, replayed complete native batches after editing the shared raw edge-feature table, and checked the compact gradients against that native program. The audit used the first development target and the first and last confirmation targets, chosen before model outcomes. All six confirmation targets entered the independent metric and lock audit.

## Dependency and split checks

The forward traversal reproduced all **40** single-donor structural records, including minimum/maximum recurrent depth, the full depth histogram, endpoint path count and recursively retrieved raw-feature slots. It walked descendants from the donor by grouping actual signed node roles and retaining the last message within each native group. Only real events with neighbor timestamps strictly before the parent query counted. Repeated uses of one event shared one feature address. Structural path counts describe potential computational uses. Attention masking and a trained readout can give a structurally present path zero practical sensitivity.

The enrollment lock records the 23 prior exclusion manifests and their SHA-256 hashes. Independent checks reproduced the hashes and compared target IDs, donor IDs and endpoint pairs where those columns were present. Graph-level samples share the underlying Wikipedia history. The design supports paired within-query comparisons, with uncertainty across six structurally selected confirmation queries. It does not provide independent Wikipedia-graph replications. Structural eligibility, enrolled paths and the independent counts are available in [the cohort](cohort.csv) and [the forward-path audit](audit/independent_path_counts.csv).

## Frozen native parity and gradients

The audit reused the verified native checkpoint loader and raw historical data. It used the checkpoint-matched FEX3 chronological prefix where it preceded the earliest donor, or replayed from reset. For each replacement it edited one original raw-feature table row, rebuilt **both directional raw messages for every complete native batch** from the donor through the query boundary, called the original native last-message memory updater, and used the original recursive embedding and logit decoder. Events preceding the query within its current uncommitted group remain eligible for strictly historical readout while memory stays at the native group boundary. The edited tensor was shared between recurrent-message construction and temporal attention. The audit restored the original row and reran the entire interval. The checkpoint's learned-parameter hash was checked again after replay.

Each case compared factual, fitting-mean, midpoint and two centered perturbed logit values. The derivative check used a deterministic random unit direction and a central dose of 1e−5. The memory-only and explicit-readout-only compact derivatives were also summed at the factual state. Registered tolerances were 1e−8 for forward parity and path-gradient recomposition, and 2e−5 for the absolute directional derivative error. The largest absolute discrepancy across audit cases is shown below.

| Split / seed | Cases | Stateful vs compact logit | Central FD vs analytic derivative | Memory + readout vs shared gradient | Restored logit |
|---|---:|---:|---:|---:|---:|
| Development 11 | 5 | 3.55e−15 | 8.29e−11 | 7.55e−17 | 0 |
| Confirmation 11 | 7 | 5.06e−14 | 1.15e−10 | 1.39e−17 | 0 |
| Confirmation 29 | 7 | 3.55e−15 | 9.63e−11 | 1.39e−17 | 0 |
| Confirmation 47 | 7 | 1.07e−14 | 1.02e−10 | 1.56e−17 | 0 |

Each confirmation seed used 42 full mutable replay variants over seven prespecified cases. The three audit processes took 6.80, 6.52 and 6.54 seconds respectively on this host, excluding Python import. These are qualification costs, separate from attribution. They establish numerical accuracy at sampled states, directions and doses. They cannot establish relative derivative accuracy at vanishing signal levels. Six confirmation games, the short and medium donors of q155663 at every seed, contained no singleton response larger than 1e−7. Their primary records remain included. Rankings at these scales can be dominated by ties or rounding. Full results and checkpoint hashes are in [the seed-11 audit](audit/native_test_11.csv), [seed 29](audit/native_test_29.csv), [seed 47](audit/native_test_47.csv) and their corresponding JSON manifests.

## Published solver and quadrature checks

On q135863 the independently registered restricted games used six input-selected, changing raw addresses. The other cells stayed observed. Separate games evaluated the direct and long donors singly and then jointly in three-plus-three event blocks. All 64 coalition logits were computed through the full native feature oracle. Exhaustive permutation averages gave flat Shapley credits across 720 orders and exact grouped Owen credits across 72 allowed orders in the two-block game. The pinned TGNNSHAP author solver ran with the adapted two-block feature valuation and its actual outer sampling. KernelSHAP used the same table. In a single event all 720 orders are allowed under either definition.

| Confirmation diagnostic across three seeds | One-event games (6) | Two-event games (3) |
|---|---:|---:|
| Maximum absolute flat KernelSHAP error vs exact flat credit | 6.11e−15 | 4.11e−15 |
| Maximum absolute temporal solver error vs exact grouped credit | 6.22e−15 | 1.96e−6 |
| Maximum absolute temporal solver credit-sum residual | 4.45e−16 | 1.95e−6 |
| Mean absolute exact grouped credit difference from observed-background singleton | 0.002112 | 0.002429 |

On this limited game, disagreement with singleton removal persisted even for exact credits. Exact flat and grouped credit differed by up to 1.87e−6 in the two-event games. This distinction and outer Monte Carlo error can both matter. Exactness on six changing cells gives no guarantee of exactness at the full 172/344 cells with a bounded coalition budget. Tables retain every cell and coalition logit in the audit directory. [Seed 11](audit/exact_test_11.csv) · [seed 29](audit/exact_test_29.csv) · [seed 47](audit/exact_test_47.csv)

All eleven registered development games passed the two-part IG sum-residual and 16-versus-32-node comparison, fixing the budget at 16 Gauss–Legendre nodes. On confirmation **88/96** games passed the registered sum-residual threshold. Failures occurred in five mixed, two direct and one long game. All eight scores and their primary comparisons were retained. The largest of these residuals was 0.01176 logit for seed 11, q143858, mixed, against tolerance 0.000126. Completeness alone cannot certify individual IG coordinates. [Development convergence](tables/ig_dev.csv) · [confirmation scores and tolerances](tables/test_accuracy.csv)

## Curvature and reference checks

For each native audit case, let raw observed, raw fitting mean, and their midpoint induce memories m₁, m₀ and m½. At the same raw-feature midpoint and query readout, a fourth controlled forward pass replaced m½ by (m₀+m₁)/2. Subtracting the two midpoint logits isolates how memory-path curvature affects this specific chord diagnostic. The remaining difference from the endpoint-logit chord measures readout curvature along the straight memory/direct-feature segment. Signed components sum to the observed midpoint chord deviation, and can cancel. Mean absolute component sizes in logit units were as follows.

| Path category | Cases | Nonlinear memory propagation | Downstream chord | Total chord deviation |
|---|---:|---:|---:|---:|
| Direct | 6 | 0 | 0.07681 | 0.07681 |
| Short | 3 | 0.004235 | 0.008479 | 0.007823 |
| Medium | 3 | 0.000276 | 0.000019 | 0.000257 |
| Long | 6 | 0.000074 | 0.000005 | 0.000070 |
| Mixed | 3 | 0.022996 | 0.022771 | 0.033627 |

For seed 11, q135863, mixed, the memory term was +0.01801 and the downstream term −0.01248. The positive net deviation of +0.00554 hides the opposing components. In these sampled long paths, memory curvature usually supplied most of a small absolute deviation. The intervention changed the whole raw row jointly; assigning an individual feature's singleton error to one GRU step from these numbers would be unwarranted. Per-batch causal-row displacements and departures from their midpoint chord are saved for every audited native interval. [Seed-11 state trajectories](audit/curvature_test_11.csv) · [seed 29](audit/curvature_test_29.csv) · [seed 47](audit/curvature_test_47.csv)

On the first confirmation target, the independently evaluated zero raw reference and fitting mean produced a mean top-16 overlap of **0.5625** for the exact singleton effects. Mean absolute-rank Spearman was 0.733 across five donors and three seeds. Top-16 overlap across seeds averaged 0.938 direct, 0.417 short, 0.813 medium, 0.333 long and 0.313 mixed. Mean observed-gradient normalized singleton MAE changed from 0.0628 under the fitting mean to 0.0651 under zero. Thus feature names can move substantially even when one approximation-error metric changes little. This is one query and multiple correlated donor and seed assessments. [Seed-11 reference check](audit/altref_test_11.csv) · [seed 29](audit/altref_test_29.csv) · [seed 47](audit/altref_test_47.csv)

## Statistical and ranking reproduction

A separate implementation verified release-file hashes, every local score and ranking hash, the global selection barrier and all signed-score magnitude orderings including tie-breaking. From the saved raw scores, independent singleton effects and sparse drop/keep logits, it reproduced 672 confirmation method-game accuracy records, all **2,688** sparse method–budget records and the seven target-cluster bootstrap intervals for normalized long-minus-short error. Maximum discrepancy after CSV round-trip was 7.11e−15 for accuracy metrics and 4.44e−16 for sparse metrics. Most calculations reuse the saved post-lock intervention values; the independent native parity test above separately checks the intervention engine itself.

Observed gradient × difference had a normalized long-minus-short difference of +0.00440 with paired query bootstrap interval [−0.01015, +0.02094]. Every non-oracle method's corresponding interval included zero. This supports the absence of a resolved mean deterioration in these six matched targets while leaving substantial uncertainty for a different donor population. [Independent bootstrap](audit/paired_test_reproduced.csv) · [raw-record reconciliation](audit/metrics_test_reproduced.csv)

## Reproduction

Use the registered TGN environment with NumPy/SciPy, float64 PyTorch, the FEX4-pinned author source and SHAP 0.47.2. After structural enrollment and compact cache generation, run the following in this experiment directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python source/independent_path.py
python source/independent_native.py dev 11
python source/audit_games.py dev 11
for s in 11 29 47; do
    python source/independent_native.py test "$s"
    python source/audit_games.py test "$s" --pair-confirmed
done
python source/verify_metrics.py
```

Confirmation commands require the release lock. Metric verification additionally requires completed unmodified score and evaluation files. The preset case rules and tolerances are recorded in [the independent registration](audit/registration.md).

## Simultaneous edits in two events

After all rankings and metrics were locked, the lead ran a supplementary full mutable replay for all six two-donor confirmation games. Each run checked the factual history, both rows at reference, both at midpoint, and each of the two possible observed/reference event corners. The largest compact-versus-native discrepancy across all 30 measured logits was 3.55e−15. This checks simultaneous edits through shared history. It adds no independent query clusters. [Recorded corner logits](audit/two_event_native.csv) · [Reproduction](source/check_two_event_native.py)
