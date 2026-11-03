# Direct TGAT event-importance pilot

User accepted the proposed direct TGAT event-score comparison. Freeze this
protocol, code and target/candidate manifest before producing method scores or
native event-removal outcomes. This is candidate-only development, not SOTA
reproduction. Preserve all earlier experiments and native source code.

## Anchor, data and candidates

- Anchor a992fd29c32f3b3c040c8c67c771d6f3d9c29e53, isolated old-camel worktree.
- Reuse the same frozen Wikipedia TGAT, two layers, recent-10 sampling and the
  four hash-verified assets in the parent pilot plan. No model training.
- Reuse the 20 previously inspected query IDs. This is not a blind target test.
- Candidate events are ALL unique IDs in each original sampled computation
  history, including recursive/source branches; not the old 8-event panel.
- Trace candidates before scoring and lock the complete sorted event-ID sets.
  No event sampling/candidate selection based on importance or deletion effects.

## Direct differentiation and implementation checks

For each candidate event e, attach one scalar message-amplitude gate a_e shared
across ALL sampled occurrences/layers. In native AttnModel, multiply seq,
seq_t and seq_e by a_e before key/value construction; src, src_t, neighborhood,
attention mask, padding and model parameters remain unchanged. This includes
both key and value effects of message scaling. Source representations still
depend recursively on their gated histories.

This defines an explicit continuous augmentation of native TGAT. All-one gates
must reproduce the native logit within 1e-6. A zero gate suppresses a token's
amplitude; it is NOT structural event deletion and does not remove attention
normalization slots. These are native autograd gradients, not gradients of the
old exact multilinear output-table extension. That old table is not used here.

Use reversible sampler-recording/aggregation hooks; no vendor edits. Verify
all occurrence counts against the independent receptive-field tracer. Check
two central finite-difference directions/query at a=1: largest-gradient
coordinate and a seeded random unit direction, epsilon=0.001; tolerance
abs(error)<=0.005+0.05*abs(autograd directional derivative). Stop if failed,
retain evidence, and do not silently exclude a query. Numerical refinement:
if the 0.001 step fails, check BOTH epsilon=0.0001 and 0.00003 and require BOTH
to satisfy the SAME tolerance; save the failed coarse check and refinements.
The original run stopped on query 19 before any native-removal evaluation.
A step-size investigation showed convergence at the smaller steps, consistent
with crossing a ReLU boundary at the coarse step. The first protocol/script
and partial outputs remain in runs/development20; the refined numerical
validation runs in a new directory. No method or score definition changed.
Require hook/finder
restoration and unchanged checkpoint after scoring. The pre-protocol smoke
checked only the first query's identity, mapping and largest derivative; no
method comparisons or new native removal outcomes were inspected.

## Frozen event scores and baselines

All scores are unsigned salience, not evidence supporting the predicted class.
For fixed query logit f_q(a), use:

1. gradient: |grad f_q(ones)|.
2. mean_gradient: |mean_r grad f_q(a_r)|.
3. agop_diagonal: diag(M), M=mean_r g_r g_r^T. This is average squared gradient
   importance, not a standalone claim about off-diagonal information.
4. agop_rank2: sum of lambda_j*v_ij^2 for the TWO largest eigenpairs of M.
   This is a fixed active-subspace activity score, not a rank chosen by outcomes.
5. integrated_gradients: absolute attribution from the zero-message gate vector
   to ones, using 64 midpoint integration points. Record signed scores and
   sum-attribution minus endpoint-logit difference as numerical completeness
   error. Zero-message baseline is not an empty native graph. No adaptive steps.
6. attention_sum: native attention averaged across heads, summed across ALL
   occurrences and layers for each event. This is a disclosed heuristic, not
   the official TempME attention baseline or an official explainer reproduction.
7. recent: event timestamp (ties by event ID).
8. random: 32 independent uniform random score vectors; average metrics over
   rankings, never pick the best ranking.

For M and mean_gradient use the SAME 16 gate vectors drawn independently from
Uniform([0.9,1.1]^n), seed 20261027+query_id. Gates above one are allowed message
amplitudes, not retention probabilities. Random ranking RNG uses
seed 20261027+query_id+1000000; finite-difference direction RNG uses +2000000.
No noise-level, integration-step, rank or method-version tuning after outcomes.
Tie-break deterministic score rankings by ascending event ID.

First save every query's scores, signed gradients, contexts and AGOP. Native
single-event-removal outcomes are measured ONLY in a separate evaluation phase.
Scores cannot read those outcomes or the old 256-vertex table.

## Shared evaluation

Primary: for each query, rank scores against native absolute single-event
removal effects |f(H)-f(H minus e)|. Report within-query Spearman, averaged
equally across 20 queries. Undefined correlations are excluded and counted.
For random average 32 within-query correlations. This measures alignment with
finite structural edits; direct message-gate sensitivity may differ.

Secondary: remove the highest-ranked 10%,25%,50% of candidate events (ceil,
minimum 1) and measure absolute native logit change, larger meaning stronger
joint influence. Class flips are not an objective or success criterion. No
positive-class-only filtering, directional clipping, or absolute-signed-score
switching after results. The metric does not distinguish supporting/opposing
evidence, and cancellation means singleton alignment need not imply joint wins.

Native intervention is exactly the existing preserve-list semantics: recent-K
sampling followed by filtering/compaction/padding, no older-event backfill.
Every method has the same query, candidate history, actual removal count and
intervention. Keep all unselected original candidate events. Full-candidate
preservation must reproduce the untouched native prediction within 1e-6.

Use paired query bootstrap (5000 resamples, seed 20261027). Primary candidate
is agop_rank2. Compare its mean primary metric with gradient, mean_gradient,
agop_diagonal and integrated_gradients; report all intervals without selecting
a winning version afterwards. A positive development signal requires positive
mean differences and positive interval lower bounds against BOTH gradient and
agop_diagonal. Other metrics/methods remain descriptive; no confirmatory claim.

No planted-rule recovery claim on Wikipedia, whose model-reliance truth is
unavailable. Synthetic known-rule benchmarking is outside this initial pilot.
TempME/TGNNExplainer/Shapley are not implemented or compared in this pilot;
they need verified connectors and shared semantics before entering a table.

## Cost, audit and stop

20 queries; 16 AGOP + 64 IG + 1 original-gradient evaluations/query, plus four
finite-difference forwards and one IG baseline forward. Record all gated/native
For failed coarse checks, two refined central differences add four forwards
per affected direction (up to eight extra/query). No extra backwards or
candidate contexts are introduced. Record all gated/native
forward/backward calls and per-method wall times. Estimator budgets differ;
this is not a runtime-matched benchmark. Maximum 240 candidate events/query,
6000 native evaluation calls and a 20-minute run budget per phase.

Separately reload the frozen model and replay EVERY distinct native evaluation
set, including full and singleton deletions. Require replay difference <=1e-6,
budget agreement, input/code hashes and original checkpoint hash. Audit calls
are additional and reported. Preserve failed or partial outputs; no silent
query drops. Stop after this comparison, without automatic sweeps, TGN support,
training, literature novelty claims or benchmark expansion.

Primary source locators from the preceding discussion:
https://arxiv.org/abs/1703.01365 (Integrated Gradients),
https://arxiv.org/abs/1510.04361 (active-subspace activity scores),
https://arxiv.org/abs/2310.19324 (TempME; future comparison only),
https://arxiv.org/abs/2604.24078 (temporal Shapley; future comparison only).
