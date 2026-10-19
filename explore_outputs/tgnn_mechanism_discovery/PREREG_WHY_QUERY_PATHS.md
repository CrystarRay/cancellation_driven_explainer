# Why diagnostic: query routes and decoder curvature

Frozen before new intervention outputs, 2026-10-16. Candidate-only exploratory
diagnostics, authorized by the researcher's request to investigate why.

## Anchor and bounded scope

- Current research: commit `54b6353`, frozen TGAT Wikipedia/Reddit checkpoints,
  existing full-panel100 artifacts and their structural, outcome-blind manifests.
- Use the first 20 cases in each existing full-panel100 artifact, in stored order.
  These cases have prior behavior results; this is not an untouched holdout.
- Two layers, recent K=10, frozen weights, CPU, one Torch thread, no training.
- Full four-condition trace-union panel, excluding candidate/displaced events;
  mask after sampling, without backfill. Only the crossing contrast is localized.
  Existing equal-retiming controls establish behavior; these new path endpoints
  are not control-adjusted excess and must not be presented as such.
- Budget: at most 20 cases per dataset plus smoke/identity tests; no parameter
  sweep, new explainer, model training, or implicit expansion to TGN.
- Existing literature anchors remain SOURCES.md. This is an internal computation
  diagnostic, not a novelty or SOTA comparison.

## Question and intervention semantics

The existing root_query transplant simultaneously changes three computational
routes: projected query used in softmax scores (routing), the unprojected query
residual before MultiHeadAttention LayerNorm, and the root-state skip input to
the final attention merger. These routes must be distinguished.

Capture both decoder inputs and the selected root's top-attention inputs from
each natural forward. Replay only that top-attention module, then the unchanged
decoder with the other endpoint's recipient embedding. Validate natural replay
against the full forward at every baseline and deletion.

For every nonempty subset of the three query routes, transplant the outside
root state into those routes in the inside computation. Also test candidate
packet (neighbor representation + edge + lag), packet + all query routes, and
event-aligned outside attention weights with recipient values. Map the displaced
outside slot to the admitted inside slot. Recapture the outside donor under each
matching event mask; do not reuse the unmasked donor for deletion responses.

This blocks the crossing-induced change along a selected route while preserving
its deletion-dependent donor response. It does not freeze a mediator globally,
prove natural-history necessity, or isolate pure softmax normalization from
query/key interactions. Hybrid activations need not be naturally reachable.

## Endpoints and rival predictions

For each intervention report signed event deletion effects and their difference
from the natural outside effects. Primary descriptive endpoint is reduction in
raw L1 profile distance, with NL1 reduction as a secondary scale check. Retain
negative restoration cases and do not truncate ratios or sum medians.

- Routing hypothesis: routing-only restores more than residual-only or
  merger-skip-only on the paired raw endpoint in both settings.
- State-transmission hypothesis: residual or merger skip restores more than
  routing; the prior root-query result was not solely attention-score routing.
- Packet/query complementarity: compute the signed per-event factorial
  `effect(packet+query) - effect(packet) - effect(query) + effect(natural inside)`.
  Nonzero L1 means nonadditivity, not consistently positive synergy.
- Decoder-curvature alternative: replace the final decoder by ONE affine map
  tangent at the natural outside, unmasked concatenated endpoint embeddings.
  Keep this same map across both histories and all deletions. Report natural
  recomposition vector d, affine recomposition vector d_linear, and exact
  residual d-d_linear; raw L1 norms, cosine and residual ratio. A large retained
  affine signal shows decoder nonlinearity is not required for that signal.
  Ratios are reference-dependent and are not causal percentages.

Use 10,000 fixed-seed target-level bootstrap median intervals as descriptive
summaries. Call one route preferentially supported only if its paired raw
restoration advantage has an interval entirely above zero in both datasets.
Otherwise report mixed/inconclusive. No threshold selection after seeing data.

## Gates and reproducibility

Hard tolerance 1e-5, fixed in advance: replay logit/local identity, all-route
self-transplant identity, attention self-transplant, reconstruction of the
existing full-query patch, and decoder affine interpolation at its anchor.
Require exact zero mass on masked attention slots. Abort on gate failure and
preserve partial/error output, rather than silently skipping a case.

Hash input artifact, config, checkpoint, data assets, diagnostic source and
vendor module; retain invocation, environment and per-event outputs. Expose a
read-only asset-root override because ignored assets are absent in this worktree.

## Decision after this diagnostic

Use the result to choose a smaller mechanism hypothesis and a prospective test
on new cases/checkpoints. This experiment alone does not establish generality,
harm to predictive quality, explainer failure, or a finished explanation of why.
