# External explainers on the frozen memory-event pilot

Requested: run the external methods absent from the previous comparison.

Reuse the exact 20 queries, eight-event conditional panels, TGN checkpoint,
134000-event initial state, 2000-event replay window, and keep-2/4/6 budgets.
Noncandidate history remains fixed. Evaluate selected histories with the prior
native replay evaluator, with removal from memory and neighbor lookup.
Selections are saved before loading the exhaustive outcome arrays.

Integrations are explicitly protocol adaptations, not paper reproductions:

- MemExplainer: official memory-update LRP, topology attribution and decoder
  attribution; depth 5, no child pruning. Match the host's update-at-end state.
  Native forward/state parity is a prerequisite. Keep nonpanel attribution and
  residual fixed, and exhaustively solve its KL objective on eight candidates
  (equivalent finite binary search, no commercial solver needed).
- TGNNExplainer: official MCTS, released Wikipedia/TGN MLP navigator; 100
  rollouts, c_puct=10. Native signed-logit fidelity reward. Enforce the same exact
  cardinalities when extracting a visited state. Synthetic link queries have
  no observed target-edge feature: use the zero padding feature, never a future
  event's feature. Reward calls actually replay histories; cached evaluation
  outcomes are not supplied to the search.
- TempME: inspect compatibility and available weights; if training is needed,
  fix and record a past-only training protocol before training. Preserve the
  motif model and loss, disclose any host interface adaptation. Never report
  an untrained model or an incompatible model's output as TempME performance.

Engineering failures and incompatibilities are reported, not turned into zero
scores. Preserve all earlier artifacts. Record source hashes, timings, forward
calls, selected IDs, parity checks, and per-query metrics. No backbone training.
