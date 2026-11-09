# Iterative pre-encoder/logit AGOP pilot

User-authorized experiment on main, 2026-11-08. All new source and results stay
in this directory. The previous layer-pair experiment and its native assets in
the popular-fish/old-camel worktrees are read-only dependencies, identified by
absolute paths and SHA-256 in each run manifest. No original results are changed.

## Fixed task

Reuse all 18 layer-pair cases (9 development and 9 previously inspected
validation cases), the frozen native MemExplainer graph-sum TGN and Wikipedia.
Keep exactly 3 of the same 8 candidate events. Replay from zero memory in the
original 100-event batch boundaries and filter query neighborhoods identically
to the parent experiment. This preserves the parent's sparse-history retention
task; it is not deletion of five events from otherwise complete history.
The reference is ALWAYS the original full-history prediction.

Gradient coordinates are actual pre-encoder features: two root feature vectors
plus their neighbor reads, raw dimension 11008. Use the parent's exact 1720D
sum-coordinate representation. g = d logit / d x; M = mean(g g^T).
Store the complete factors, not an event-gate or diagonal substitute.
Selection uses mean squared affine logit residual, including the AGOP quadratic
term and offset terms. Replay acceptance minimizes absolute probability error
against the fixed reference, exactly as the old +8 search did.

## Loop fixed before new outcomes

Four rounds, at most eight new selection probes per round. Round 1 reproduces
the old full-candidate fit, singleton mapping, best subset and seven one-swap
alternatives. Verify scores/proposals against the saved parent experiment.
Later rounds center on the best replayed keep3 history. Replay each single-bit
toggle (removal or reinsertion) to rebuild an additive local feature map.
Fit five logit-gradient contexts: center and the same four event-index toggles
chosen in the parent fit. Thus both features and derivatives reflect the new
history, while absent events remain eligible to return.

Rank all 56 keep3 subsets using the local surrogate. Probe the best unvisited
subset and up to seven unvisited one-swap neighbors of that proposal. Accept
only an actual probability-error improvement; preserve the best incumbent.
Continue for four rounds even after a non-improving round, trying unvisited
proposals. If the center is unchanged, reuse its identical fit. Stop if no
unvisited candidates remain. There is no tuning of the round count on results.

## Comparisons and accounting

- Original one-round AGOP (+8), reproduced as round 1.
- Refitted AGOP, all four rounds reported.
- Frozen initial AGOP/tangents, also four rounds with refreshed local feature
  mapping and the same proposal/acceptance rule. This isolates refitting from
  additional search and remapping.
- Native MemExplainer contributions, restricted to the same candidate pool,
  using the parent's signed-contribution subset objective. Report initial and
  the existing +8 variant; this is a restricted native attribution baseline,
  not a claim of rerunning its unrestricted end-to-end protocol.
- random8: exact expected best of 8 uniformly sampled distinct keep3 subsets,
  as defined in the parent experiment.
- Random with budgets matching search probes and ALL unique calibration/search
  replay calls for each method/round, capped at the finite 56-subset pool.
  This matches replay counts only, not AGOP backward cost. Charge local mapping
  and gradient-context history replays, even when their logits are not used for
  acceptance. Record cached state reuse, gradient counts and wall times.

Selectors must not read the exhaustive outcome cache. After all methods for a
case finish, seal their selections, then use that cache only to calculate exact
random expectations/oracle and audit selected predictions. Independently replay
final selected masks and check native-cut forward parity and finite-difference
logit derivatives. Save per-round fits, predictions, proposals, errors, costs,
source hashes and paired query-level differences. Bootstrap intervals are
descriptive: these queries and model have already been inspected and queries
share histories. Preserve both wins and failures. This is a pilot of the loop,
not fresh holdout confirmation or a SOTA/novelty claim.

One CPU thread, float64. No training; bounded 18-case experiment. Native
MemExplainer attribution-generation cost was paid in the parent study and is
not included in this run's baseline selection time.
