# TGAT signed history-path alignment: complete bounded test

2026-10-14. Candidate-only exploration explicitly authorized by the researcher.
Anchor: exploratory branch exp/sampling-cliff-pilot at commit 54b6353 plus archived
Why/history-prediction/organization-match runs and the two original frozen TGAT
checkpoints. One candidate, no adaptive feature search, training, vendor edit or
TGN experiment. This is a computational-mechanism test, not a novelty claim.

## Candidate property and derivation

Hypothesis: contributions of the same old event through multiple lower-history
paths can reinforce or cancel. Signed alignment predicts the event's crossing
response better than path count/attention magnitude, and predicts changes caused
by rebinding history at approximately matched replacement size.

For a baseline condition t, cache all four one-layer calls (two root states and
two batches of root-neighbor states) and both top-root inputs. For readout event B,
mask B at the TOP ONLY and replay the trained top attention/mergers/decoder.
This gives a frozen-message deletion effect d_frozen(B,t). Differentiate this
direct-masked replay with respect to its baseline lower representations: root
states, neighbor-Key inputs, and neighbor-Value inputs as separate leaves.

Separately mask B inside each cached ONE-LAYER packet and compute local state
differences dh_B; do not evaluate the full masked query/decoder. Form per-path
terms a_p=gradient_p dot dh_B. The fixed first-order forecast is
`d_hat(B,t)=d_frozen(B,t)+sum_p a_p`.
No fitted coefficients, direction reversal, or learned classifier. Cross-condition
history score is R_hat=sum a_p(inside)−sum a_p(outside). Predicted full signed
crossing change adds the frozen crossing change. Value-only and no-Value
ablations are saved. Root-state gradients include projected Q, residual and
merger routes; do not call all of these Query matching.

Across crossing, align path terms by endpoint, root/root-neighbor EVENT ID, and
route (root,Key,Value), assigning absent paths zero. Define coherence as
`abs(sum cross_path_terms)/sum abs(cross_path_terms)` (zero if budget zero).
Save the signed terms and their absolute budget; cancellation is a quantitative
description, not independent evidence when computed from the same forecast.

This is a local Jacobian approximation using unmasked OUTSIDE AND INSIDE
baseline activations, top-only masks, and local lower-layer counterfactuals.
It is NOT a raw-history-only or outside-only forecast. Local counterfactuals
compute part of the model; accurately approximating the full model is not a new
architecture or a novel causal law. Exact recomposition from those local states
is a separate identity gate, never the prediction score.

Deletion replay preserves native padding, including empty windows. Locally
removed slots are packed and filled with node/edge ID-0 inputs and the proper
encoded padding lag. Direct top masks use the native padding representation.
This matters because a finite all-masked softmax is not automatically zero.

## Fixed scope, data and panel

Same Wikipedia/Reddit checkpoints, two layers, recent K=10, CPU float32, dropout
zero. Development: first 20 old history-prediction contexts per dataset. These
are examined follow-ups used for implementation diagnostics and descriptive
comparison; no tuning based on their prediction accuracy.

New evaluation: same structure-only SHA256 selection over last 15% frame, seed
20261013, one context per case. Exclude contexts AND targets in every prior
dataset-specific selection file in the report directory AND results directory.
Take the next 100 new contexts per dataset. Freeze probes before model features.
Keep all cases and all negative/neutral results. Histories/endpoints can overlap;
new queries on the same checkpoint/time frame are not new-model generalization.

Build full baseline fields for four equal-amplitude conditions and identify
events retained in both crossing fields, excluding boundary A/X. Readout panel
is the UNION of (a) all retained root events and (b) all retained events in A/X's
lower packets. No cap within this targeted panel (at most about 39 IDs). This
includes shared ancestors previously excluded by safe-packet studies. Mark
root-only, candidate-ancestor and deep-only/shared-path strata. Do not use this
as a full-stream estimate.

## Prospective prediction and matching lock

Prepare all new/development baseline/local features before any NEW full-query
deletion labels. Save every forecast, path term, panel and intervention choice
in locked files. No label file or full masked-query logit may enter preparation.
Unmasked baseline logits are identity values only. Models/feature definitions
are frozen before labels. Two smoke cases per dataset stay in the final sets.

Temporal rebinding candidates: reuse the 64 deterministic valid-slot permutations
and the three <=2% gap-norm calipers from the prior organization study. Preserve
content, lag multiset, count/mask, current raw edge and root lag. Require >=5%
weighted Value-vector change and >=half valid slots moved. Baseline candidates
are ranked by message-direction change; consider at most the first EIGHT that
pass native calipers at both inside times. No radial rescaling.

For each candidate, forecast all targeted readout events at crossing_inside.
Original outside features stay fixed. Choose candidate+focal B by largest
predicted history-residual SIGN FLIP strength `min(abs(R_hat_original),
abs(R_hat_rebound))` when signs oppose and both exceed .01. If no such pair,
choose largest predicted signed residual change. Deterministic index/event-ID
tie-breaks. Retain no-match and no-predicted-flip statuses. This is input/prediction
selected, not random intervention prevalence. Save all candidate scores.

Rebinding must be EVENT-ID COHERENT under deletion: each surviving event keeps
its assigned encoded lag; removing B removes B's assigned pair, without shifting
the assignments of other events or sending valid content into padding. A joint
content+time permutation reorders surviving pairs and is an algebraic null.
These activation interventions can be off-manifold and are not graph rewrites.

## Actual labels, controls and path intervention

Evaluate natural full-query no-backfill deletion profiles on the targeted panel
at all four conditions. Raw effects are baseline logit−masked logit. For B,
`C_full=d_full(inside)−d_full(outside)` and
`R=C_full−[d_frozen(inside)−d_frozen(outside)]`.
R measures a specified recursive-path residual, not all temporal causality.
Primary directional prediction is sign(R_hat) versus sign(R). Also evaluate
full signed C and absolute-importance change |d_inside|−|d_outside|, without
conflating their meaning. Time-control changes are reported separately.

Compare frozen-only, all signed paths, Value-only, no-Value, and deterministic
direction-scrambled cross-path terms preserving each term's magnitude (seed
20261014+target+B). Counts and attention-path exposure predict unsigned magnitude
changes only; do not pretend unsigned attention can predict a signed score.

On a locked diagnostic subset (first 2 ancestor IDs and then first 3 other panel
IDs, maximum 5), also evaluate actual deletions while restoring either (i) only
neighbor-Value historical input blocks to baseline by root-event ID, or (ii)
only the two root historical states to baseline. Other routes remain naturally
masked. Compare predicted Value/root terms with these observed path effects.
These are controlled sufficient-route interventions, not unique necessity.

For each matched intervention's focal B, measure original/rebound/joint-null
full responses and frozen replay at all four times. Test predicted residual
shift direction and, where preselected, residual sign reversal. Preserve
noncrossing controls; no post-label selection of a successful event/permutation.

## Metrics and continuation criteria

Neutral tolerance fixed at .01 logit for directional meaningfulness. Keep all
events; direction accuracy is reported on |actual target|>=.01 alongside its
coverage and all-event MAE/RMSE. Also report three-class negative/neutral/positive
accuracy and balanced accuracy, root/deep/shared-path strata, and case-averaged
rank correlation. Event-level rows are not independent cases: use query-cluster
bootstrap (10,000 resamples) for primary accuracy, paired MAE differences and
intervention success intervals, resampling cases with all their events.

A replicated natural-direction candidate requires on BOTH new 100-case sets:
>=30 contexts with meaningful residuals; residual sign accuracy >=.65 and 95%
lower bound >.50; signed forecast better all-event residual MAE than the
direction-scrambled forecast with positive paired cluster-bootstrap lower bound.
Report full signed-role and absolute-importance prediction separately; do not
claim these passed from residual-only success.

A replicated directed-intervention candidate additionally requires >=20 locked
predicted residual flips per dataset and >=60% ACTUAL corresponding flips with
95% lower bound >.50; both endpoints must exceed .01 with expected signs.
Also report predicted residual-shift sign accuracy, INCLUDING failed/neutral
flips; low flip coverage is inconclusive, not a reason to loosen thresholds.
All gates may fail; no feature search after either failure.

Identity gates: native versus cached-top forward <=1e-6; dual Key/Value replay
with equal leaves <=1e-6; exact local-state recomposition versus actual full
masked query <=1e-5; joint-null and coherent masked-permutation equivalence
<=1e-5; restored Value/root paths must affect only their intended routes.
Finite-difference tests check derivative signs and route partition. Report exact
errors, control contrasts, source/asset hashes and independently recomputed
raw metrics. No hidden numeric amendments after results.

Budget: one CPU/compute thread, no GPU/model training, <=60 minutes for the bounded
main job. Preserve failed attempts. Archive protocol, spec, configs, sources,
selection/prediction locks, local numeric diagnostics, raw full/clamped profiles,
environment, commands and audits. No global novelty claim or literature-complete
claim follows from these experiments.
