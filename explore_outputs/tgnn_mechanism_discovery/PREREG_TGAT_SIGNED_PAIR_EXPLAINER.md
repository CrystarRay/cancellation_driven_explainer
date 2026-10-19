# Signed pair explainer: bounded candidate experiment

2026-10-17. Candidate-only exploration on `exp/tgat-signed-explainer`, anchored to
the released TGAT Wikipedia/Reddit checkpoints and the completed opposing-history
mechanism. The researcher has changed the application goal to a better explainer.
This first candidate explains factual and counterfactual *pairs of historical
event deletions* in a fixed six-event local pool. It is not yet a general
end-to-end TGNN explainer or an external SOTA comparison.

## Fixed query and candidate selection

For each dataset, use the published local QIEA-TGX TGAT `test_existed_fac`
100-positive-target CSV (source/destination/timestamp/event ID); verify every
row against this repository's processed events. SHA256-sort the rows with key
`signed-pair-20261017:{dataset}:{event_id}`, then take the first40 targets whose
visible one-hop recent-K root history contains six distinct nonzero events.
No model outputs are read during selection. Candidate pool: three most recent
distinct events from each endpoint, then fill remaining slots by recency from
the union. The same six candidates and K=10, two-layer released TGAT model are
used for every method. Record exclusions, source/asset hashes and exact target
IDs before any explainer output. Queries come from a previously published
benchmark target list, but this 40-target subset is not the published full
evaluation or an untouched global population. Previous mechanism cases do not
determine membership. One fixed-window, strict-prior, no-backfill context per
query; mask after recent-K selection. This changes the intervention semantics
relative to QIEA's published subgraph-preservation evaluation, so published
scores cannot be numerically compared.

## Candidate method and controls

For target baseline logit f0 and six candidate events i, get six **native**
single-deletion logits fi. Define signed singleton deletion effects di=f0-fi.
The no-interaction baseline predicts pair logit fadd_ij=fi+fj-f0. This is a
strong, equal-native-query control and exposes opposing signed evidence.

The candidate caches one baseline first-layer trace. For each i it computes
the one-layer history packet change when i is locally removed; these changes
are summed for an arbitrary pair. It applies direct root masks for both events,
then re-evaluates the original top attention, LayerNorm, merger and decoder.
This gives surrogate g(D), where D is a removed event set. Pair interaction
estimate tau_ij=g({i,j})-g({i})-g({j})+g(empty). The **calibrated signed
interaction** prediction is fCSI_ij=fadd_ij+tau_ij. Its explanation returns
(di,dj,tau_ij), the predicted pair effect di+dj-tau_ij, and whether the
components oppose. Unlike the equal-budget additive control, this model
accounts for interactions from reusing/losing historical packets. Local
first-layer responses are still only a superposition approximation; overlapping
deletions may break it. No trained explainer weights or posthoc calibration.

For all15 pairs, CSI and additive each predict logits *before any native pair
outcome is computed*. Write immutable `selections_{dataset}.json` containing
all predictions and selected pairs, with a SHA256 manifest. The factual task
chooses the pair to remove that minimizes predicted `|f0-fpair|`; the retained
four candidate events are the factual explanation (other receptive-field
events remain present). The counterfactual task chooses the pair maximizing
`sign(f0)*(f0-fpair)`, toward a prediction flip. Tie-break lexicographically
by event IDs. Baselines: additive on the exact same six singleton calls;
recency pair (two most recent IDs); full native pair oracle as an upper bound,
computed only in evaluation. No result-driven pair, seed, query or threshold
selection. Return positive and negative singleton evidence for every query;
report neutral/failed-flip cases rather than dropping them.

## Held-out native evaluation and gates

Only after both selection files are finalized, score all15 native pair masks
per query and save raw logits. Compare within query:

1. Mean absolute error over15 pair logits. Gate: CSI improves the per-query
   MAE over additive, with dataset mean>0 and query-bootstrap95% lower>0,
   separately on BOTH datasets.
2. Factual selected-pair probability error `|sigmoid(f0)-sigmoid(fpair)|`;
   lower is better. Gate: paired additive-minus-CSI mean>0 and bootstrap lower>0
   BOTH datasets. Also report exact-logit error and oracle gap.
3. Counterfactual selected-pair signed probability margin gain
   `sign(f0)*(sigmoid(f0)-sigmoid(fpair))`; higher is better. Gate: paired
   CSI-minus-additive mean>0 and bootstrap lower>0 BOTH datasets. Report flip
   fraction, signed logit margin, and oracle gap.

Use deterministic query bootstrap10,000 draws, seed20261017; queries are units,
not 15 independent pair replications. Report all three gates independently;
call the candidate better on this bounded pilot only if either explanation
selection gate AND pair-MAE gate pass on both datasets. Also report wall-clock
selection times and native/surrogate call counts. Do not interpret pair oracle
as a runnable explainer at equal budget or compare numeric results to published
QIEA/TempME scores.

## Identity checks, resources and interpretation

All unmasked reconstructed logits must match native baseline within1e-6.
Each singleton surrogate output should match the corresponding native
single-deletion logit within1e-5; if this fails, record it and stop, because
the interaction correction then has an ambiguous implementation. After
evaluation, every pair output is freshly replayed through an independent native
finder on the fixed first2 queries/dataset (tolerance1e-5). Run synthetic
no-interaction, opposing-sign, direct-root-mask and deterministic tie tests.
Freeze source/asset/protocol/target hashes before outputs. No new model training,
no vendor or previous evidence edits. At most two concurrent CPU dataset jobs,
one compute thread/job,20min/job; analysis/audit20min CPU. Keep all failures.

If no gate passes, retain candidate and result as a failed experiment. Any
later variants require a separate protocol and new held-out cases. A positive
pilot would support only this six-event pair task on TGAT and this fixed
intervention, not general explainability superiority, natural-history causality,
TGN transfer, or literature novelty.
