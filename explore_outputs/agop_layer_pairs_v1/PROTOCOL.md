# Native layer-to-layer AGOP, frozen 2026-11-08

User requests different actual model outputs with respect to different actual
input features, then event selection. All Jacobians here are ordinary autograd
of continuous internal tensors. Event-retention gates are NOT differentiation
coordinates. No model training or RFM iteration.

Anchor: original MemExplainer graph-sum TGN, checkpoint SHA-256
1227f396bc621a2d41f590c00b1a7b5578bcc5fdc6ac7a49dadbd2008160c5ef,
native.py from old-camel commit 6e411f16024d6a9c6bcf32188f6cf5de0239718b.
Wikipedia; the three existing cutoffs; cases at positions 8:14 of each old
20-case list. These 18 queries were NOT in the previous 24-query gate sweep,
but were used in older memory research. First three per cutoff are development,
last three are validation. Eight candidates, same endpoint-covering recency
rule as the previous experiment; keep three for event selection.

## Input cuts and reachable outputs (32 pairs)

1. endpoint pending raw messages (2*688): updated endpoint memory (344),
   pair embeddings (344), pre-logit (172), logit (1), probability (1).
2. endpoint pre-update memory (2*172): the same five outputs.
3. all candidate-support query-time memories (R*172, including padding node0):
   pair embeddings, pre-logit, logit, probability. R is fixed within a query.
4. pre-encoder read features: two roots' node+zero-time features (2*344) and
   two endpoints' ten neighbor [node+memory,time,edge] features (2*10*516),
   totaling11008: neighbor sum after ReLU (344), embeddings, pre-logit, logit,
   probability. This explicitly includes pre-logit wrt pre-encoder features.
5. graph-sum fusion input to linear_2 (2*516=1032): embeddings, pre-logit,
   logit, probability.
6. pair embeddings / decoder input (344): decoder preactivation (172),
   pre-logit, logit, probability.
7. decoder preactivation (172): pre-logit, logit, probability.
8. pre-logit (172): logit, probability.

GRU cuts are the final pending update at query time and cover the two query
endpoints; other nodes and earlier event recurrence are held as context. They
are NOT gradients through every past update. Current-memory cut covers all
nodes in the eight-event support. Padding semantics, the source graph-sum's
actual lack of padding masking, and original 100-event batches are preserved.
IDs and discrete neighbor selection are fixed context for each derivative.

For partial cuts (message/old-memory/current-memory), varying input tensors
holds other branches at the all-eight-event context. Fit/held feature tensors
come from actual replays; their combinations with fixed side branches are
explicit internal interventions, not claimed to be naturally occurring states.
Complete encoder/decoder cuts reproduce native outputs exactly.

## Stage 1: representation geometry before event selection

For each query fit M_xy = mean_c J_xy(c)^T J_xy(c) at five prespecified feature
states: full candidate history and four single removals chosen by fixed seed.
Use four disjoint, fixed-seed two-removal histories for held-state evaluation.
No keep3 outcome is read during this stage. No tuning of layer choices.

Primary equal-dimensional subspace budget: top4 eigenvectors; retain only
positive numerical modes and report actual rank. Report same-output held
Jacobian energy capture and held target-probability gradient energy capture;
the latter supplies a common predictive criterion across output definitions.
Compare top-coordinate diagonal subspaces and the exact expected capture of a
uniform random subspace of the same effective dimension. Last-layer scalar
cuts are algebraically easy controls, not proof of universally better features.
Report perturbation prediction error at a fixed held state using paired ±
1e-4-relative-norm perturbations in a leading learned direction. Two-step
directional finite differences at 1e-5 and 1e-6 check all pair types; failures
are retained, never repaired by selecting a more favorable step after outcomes.

Pre-encoder neighbor reads enter a linear map followed by summation. Its full
11008D Jacobian has equal derivatives across its ten neighbor slots. Use the
exact orthonormal sum-coordinate representation (1720D) for eigensolvers and
storage; the raw 11008D input and native forward are audited. This is lossless
for these Jacobians, not a learned projection or a replacement by event gates.
Metric files are exact factored operators, not only diagonal/event matrices.

Stage1 reports and fit hashes are sealed BEFORE any event selector is evaluated.
No single 'best representation' is chosen across incomparable input spaces
solely by eigenvalue concentration. All 32 pairs continue to stage2.

## Stage 2: explicitly bridge feature metrics to event selection

Measure x_full and eight true singleton-deletion x_minus_e tensors using
native replay; define dx_e=x_minus_e-x_full. Predict a retained set's input by
x_hat(S)=x_full+sum_{e deleted} dx_e. No exact keep3 features enter selection.

For each fit context x_c, complete-cut prediction is
y_hat_c(S)=f(x_c)+J_c[x_hat(S)-x_c].
For partial cuts use f(x_c,C_full) and add separately measured direct side-path
contrasts sum_deleted[f(x_c,C_minus_e)-f(x_c,C_full)]. This includes changed
neighbors, pending-update presence, and non-intervened memories/messages.
It is an additive approximation with interactions omitted, not exact deletion.
Compare the same partial cuts WITHOUT that side-path correction as an ablation.

Score sets by mean_c ||y_hat_c(S)-y_reference_full_history||^2. This contains
AGOP plus affine offset terms. Compare full metric, top4 projected Jacobians,
and diagonal quadratic-score ablations on the same candidate pool. Stage1's
subspace geometry and stage2's full metric are distinct reported objects.
Enumerate all56 keep3 sets in the surrogate only; seal selections and seven
best one-swap correction proposals for all18 queries before native outcomes.

Evaluate native keep3 histories with both memory and neighbor deletion. Four
additional replay controls per query verify reproducibility. Enumerate all256
binary histories for diagnostic/reference purposes, not selection information.
Recency, original signed LRP restricted to this pool, exact random-set mean,
and exact expected best of8/17 random sets are controls. Feature mapping costs
9 native history replays plus gradients; correction adds8. Stage1 evaluation
costs and derivative/frozen-input side-path forward costs are reported, not
treated as free. Random17 matches only subset replay count, not total compute.

After all proposals are sealed, use development initial probability error to
choose one full-metric pair; lock this choice before reading validation native
keep3 predictions. Report all validation pairs as descriptive rankings and
identify the dev-selected check separately. No winner-driven reruns.

## Budget, verification and evidence

CPU, one thread, float64; <=30 minutes measured experiment compute, <=8GiB
process RSS target. Preserve completed evidence on failure. Source/case locks,
native-cut parity, independent finite differences, eigensolver residuals,
AGOP quadratic identities, and selection locks precede claims. Source support
is original local modules and previous audited Host; AGOP background is the
already resolved https://arxiv.org/abs/2212.13881. Frozen explainer reference:
https://arxiv.org/abs/2607.07716. No novelty, SOTA, or accuracy improvement claim.
