# Partner-geometry event explainer versus native MemExplainer

Frozen before new comparison outcomes. User explicitly requested the complete
experiment after approving independent AGOP geometry and native attribution
comparison. Existing isolated worktree; candidate-only research outputs here.

## Anchor, scope and case selection

Frozen checkpoint: ../agop_mem_native_v1/frozen_model.pth, SHA256
1227f396bc621a2d41f590c00b1a7b5578bcc5fdc6ac7a49dadbd2008160c5ef.
Native MemExplainer source commit28cc0c2ab373689d9c66df46cf20112b4b8b9bb0,
one-layer graph-sum Wikipedia TGN,172D memory, GRU, last-message aggregation,
identity messages,10 temporal neighbours, original100-event batch boundaries,
ordinary float64 explanation. No model retraining or attribution-rule changes.

Three independent history cutoffs142000,146000,150000. At each cutoff sample20
positive query events from the following500 rows, fixed seed2026110113, at most
one query per source globally. Exclude the20 earlier native-comparison source
anchors,20 previous mean-residual geometry anchors, and five earlier anchors.
Selection uses event structure only. Actual query timestamps are retained;
no event after its cutoff enters any history. This is60 cases, one checkpoint,
one dataset and three timepoints, not a complete paper/multi-model benchmark.

Trace the final2000 rows with unchanged native memory backtracking, depth5,
no child pruning. Common candidates come independently from topology and
last-message update structure. Verify their support against native attribution
for every query before geometry fitting. All candidates, no top-k prefilter.

## Concrete bridge from geometry to explanation

Each case has candidate set C. Replay all C from zero memory to obtain M_C;
filter neighbour lookup to C. The full-history reference logit is z_full and
the candidate-base logit is z_C. This candidate-only conditioning matches the
previous native event-selection prototype, not the full-history state of the
previous95.17% geometry diagnostic.

For each event e, replay C without e and measure delta_e=M_(C-e)-M_C. Also
measure h_e, the target-logit change when removing e only from neighbour reads
with M_C fixed. These measurements are shared by every gradient-based method.
All impacted node memories are retained; no target-only delta approximation.

Compute the current target gradient g wrt candidate-incident memories and query
endpoints at (M_C,C). For every nonpadding node read by this query, fit a local
172D AGOP from64 other partner queries at the SAME M_C, neighbour context and
timestamp. Fit partners follow the node's bipartite role (user as source, page
as destination), with up to16 historical partners and the rest historically
unobserved partners drawn from the opposite-role past-node universe. Exclude
every held-out target pair from fitting. Fixed seeds per case/node; no outcome
filtering. These partner queries are probes, not labelled negative examples.

For each local A, mu=mean(g_partner), u=mu/||mu||, P=I-u u^T. Learn seven
directions from P A P. Use the same geometry and current target g for:

1. mean_direction: project target g onto u in every read-node block.
2. mean_residual: project target g onto u plus seven learned residual directions.
3. mean_random_0..3: project target g onto u plus seven random orthonormal
   directions in its complement; evaluate all four seeds, never choose best.
4. agop8: project target g onto each block's top8 AGOP eigenvectors.
5. agop_full_span: project onto every numerically positive empirical AGOP
   direction (relative cutoff1e-10, absolute1e-20).
6. target_gradient: unprojected current target gradient, mandatory control.

Mean-direction projection preserves the target's coefficient/sign on the mean
axis. It is not the raw signed partner-average gradient used as a prediction
gradient, nor the earlier mean(abs(gradient)) gate score. Geometry is blockwise
per node; it does not estimate a dense cross-node AGOP. Full span is an
unweighted projection, not the older weighted AGOP quadratic event score.
If the fitted mean norm<=1e-12, use fit AGOP's first direction and report it.

For method m, r_e=h_e+g_m dot delta_e. Predicted target error for retained S is
(z_C-z_full)+sum_(e in C-S) r_e. Select exactly k events minimizing its square.
Use exact cardinality closest-subset optimization (meet-in-the-middle, same
search completeness as native selection), qualified against exhaustive toys.
No actual selected-history outcome is used to choose a subset.

Native MemExplainer keeps original topology attribution, memory backtracking,
normalization and decoder contributions, and the original exact-cardinality
Bernoulli KL objective. As previously, exact finite optimization replaces
unavailable MOSEK without changing the objective. Recency is an additional
simple control. AGOP never consumes native LRP values.

## Outcomes and controls

Retain k=1,2,3,4,5, capped at candidate count; primary k=3. All nonselected history
is removed, including old prefix memory. Evaluate every distinct selected
history using full unmodified native forward/state updates.

Primary strict intervention filters both memory history and neighbours to S.
Secondary official-memory-only intervention replays S but retains original
neighbour lookup. Same frozen selectors in both protocols. Report absolute
probability error (primary), KL(original||selected), absolute logit error,
candidate counts, retained fractions, and timing. Native source/evaluation
meaning is frozen. Do not compare the two protocols as a method improvement.

Main paired comparisons: mean_residual vs mean_direction, mean_random averaged
over four seeds per case, target_gradient, and native MemExplainer. Report
means, medians, wins/ties/losses, by-timepoint tables, all budgets and descriptive
bootstrap intervals stratified by timepoint,5000 draws. Seeds and candidates
are not independent queries. Single checkpoint/shared graph limits inference.

Mechanism diagnostics: actual target-gradient energy retained by each projector
(before seeing deletion outcomes); direct-read contribution magnitude; fitted
surrogate residual versus actual selected-history residual. Compare these to
explain failure as well as success, without modifying selectors afterwards.

Lock all methods and selected event IDs for all60 queries before reading any
selected-history outcome. No test-based rank, partner count or budget tuning.

## Qualification, artifacts and budget

Check native versus optimized warmup/update and memoized attribution at an
ordinary and traced batch for each cutoff. Verify native output/logit parity,
LRP conservation before and after official removal of padding contribution.
Keep padding residual cases. Compare candidate-only replay and one singleton
replay per case against complete native update. Three random target-gradient
finite-difference directions per case, two steps1e-5 and3e-6 times max memory
norm, tolerance1e-7+0.005*max derivative magnitude. Verify geometry orthogonality,
target-pair exclusion and exact-solver toy results. Report every failure;
do not filter cases by method success. Preserve failed attempts if any.

CPU90minutes,16GiB intended working-set cap, one thread per process, no GPU.
Complete all60 cases and locked variants within this scope; no additional model
or dataset sweep. Save raw fits/deltas, selections, tables, source/case/selection
locks, plots, Chinese interpretation, runtimes, hashes and comparison limits.

Support for geometry requires improvement over mean/random controls as well as
competitive fidelity. Better gradient capture alone does not establish a better
event explainer. A negative result is a valid completed experiment.
