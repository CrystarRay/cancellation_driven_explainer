# TGAT history organization at comparable replacement magnitude

2026-10-14. Authorized bounded mechanism follow-up, TGAT only. Existing
Wikipedia/Reddit two-layer checkpoints, K=10, eval/dropout zero, no model training,
vendor edits or TGN work. The 100 contexts per dataset from the preceding history
prediction holdout are now previously examined follow-up cases, not untouched
confirmation data. Preserve their order, all ineligible cases and every failure.

## Intervention and outcome-blind matching

Only the entering event X's lower attention packet is manipulated, at its
root-neighbor branch. Reassign existing encoded historical lags across valid
event slots. Event content (node and edge features), lag multiset, mask/count,
current X raw edge feature, root-level lag and model weights remain fixed.
The intervention is an activation-level edge–lag rebinding, not a timestamp edit
to the graph. It may be off-manifold. Jointly permuting all packet fields is the
algebraic null; it preserves the unordered event–lag pairs.

For each case enumerate up to 64 unique nonidentity valid-slot permutations,
including reverse and cyclic shifts, with deterministic seed 20261014+target ID.
At least 3 valid slots and movement of at least half the valid slots are required.
Use baseline activations only (no deletion outcomes, logit differences, or
dependency metrics) to select a permutation. Relative to departing event A,
match all of these to original X within **2%**: full-token projected Value-gap
norm; outside departing-attention-weighted Value-gap norm (the previous full
contrast numerator); projected Key-gap norm. Require at least a **5%** change in
the weighted Value-gap vector, so the match is not a numerical no-op. Among
admissible candidates select the greatest vector-direction change, deterministic
index tie-break. This is input-selected and does not estimate random-permutation
or naturally occurring prevalence. No radial rescaling or synthetic norm fix.

Matching uses crossing_inside baseline packets, with outside A/attention as
reference. Native application of the selected permutation must recheck all
three 2% calipers at crossing_inside AND inside_control before outcomes. No
caliper relaxation or outcome-based replacement. Cases without a match remain
ineligible. Freeze all selected permutations and readout panels in a lock before
new behavioral outputs. Baseline logits may be captured for identity only; they
must not choose candidates. Coverage below 30 cases in either dataset makes the
cross-dataset experiment inconclusive, regardless of effect strength.

## Factorial comparisons and measurement panel

Use original, time-rebound, and joint-permutation-null packets at all four
existing equal-step conditions: outside_control, crossing_outside,
crossing_inside, inside_control. X is absent from the treated top window in the
two outside conditions, where the organization intervention is therefore off.
Within each inside condition rebind the same valid chronological ranks.

Primary readout: events retained in the top windows across crossing on either
prediction endpoint (same event-ID panel for all conditions), excluding A/X and
every event in either A or X's lower history at all four baseline conditions.
Require at least 3 readout events. This safe retained-root panel is intentionally
narrower than the earlier full-field nonboundary panel. Deletions mask after K,
without backfill, everywhere in the actual TGAT recursion. Assert packet
invariance for every tested deletion to prevent changed slot/mask alignment.

For each organization o, store raw deletion-effect vectors E(o,t)=baseline−mask.
Form the vector crossing change C_o=E(o,inside)−E(o,outside), plus the two time
control changes. The organization × crossing interaction is
`I_cross=C_rebound−C_original`; analogous I_out and I_in use their time pairs.
Primary effect size is
`mean_abs(I_cross) − max(mean_abs(I_out), mean_abs(I_in))`.
Do not infer signed synergy from this nonnegative norm. Save signed coordinates,
signed mean, raw L1, NL1 profile comparisons, and per-case original/rebound
crossing-minus-control NL1 excess. A nonlinear NL1 difference is not a raw
factorial interaction. Compare the joint-null interaction separately.

## Frozen-message comparator

For EACH condition/organization capture both native top-root inputs. Recompute
the original trained top attention, LayerNorm, mergers and prediction decoder
from those same inputs. At baseline this must reconstruct the actual TGAT logit.
During event deletion freeze all lower-layer inputs and root historical states;
only mask the deleted event's slots in the top windows. Thus attention
renormalization and downstream nonlinearity remain, but recursive deletion
propagation is removed. This is a mechanistic comparator, not a trained
one-layer TGAT or a causal architecture comparison.

Compute its raw I vectors and its control-adjusted effect size F exactly as for
full TGAT. Also report `mean_abs(I_full−I_frozen)` for crossing and controls.
Full effect larger than frozen does not establish a unique mechanism; similar
effects suggest upper aggregation of different messages is sufficient here.
No output difference is expected when ALL actual downstream inputs are matched.

## Predeclared gates and scope

One CPU/compute thread, <=60 minutes total bounded run. Before main execution
run up to 2 eligible smoke cases per dataset; they stay in the final set.
Native recorder/self-patch and frozen baseline errors <=1e-6; joint/inverse-pair
equivalence and safe packet errors <=1e-5 (retains the earlier float32 safety
bound); selected representation reapplication <=1e-5. All errors reported.

Report case-bootstrap 95% median CIs (10,000 resamples), medians and counts,
including zeros/negatives. A replicated organization-sensitive candidate requires
coverage >=30 per dataset, median full effect >=.01 logit per readout event,
95% lower bound >0, and >=60% cases full effect >.01, on BOTH datasets. A stronger
cross-layer amplification candidate additionally requires paired
`full_effect−frozen_effect` median >=.005 with 95% lower bound >0 on BOTH.
These are exploratory continuation gates, not universal effect thresholds.
Report any nonzero residual vector interaction without renaming it positive
amplification if the paired gate fails.

No prechosen signed increase/decrease is predicted; this is a two-sided
organization-sensitivity test. It cannot establish a natural trigger/suppression
rule, unseen-case prediction, natural necessity, or novelty. In particular,
matching scalar gap norms leaves vector direction and attention matching free;
the frozen-message comparator is essential to interpretation. Keep one fixed
permutation per case; no search after behavioral results.

Archive selection lock, candidate matching diagnostics, baseline projection
vectors, safe panels, raw full/frozen profiles, config/protocol/source/asset
hashes, environment, commands and tests. Preserve prior run artifacts.
