# Comparability

## This pilot
All selectors use the same frozen model, query, eight candidate events, and retained-event budget. Other history remains present. Removed events affect both native memory replay and temporal-neighbor lookup; older neighbors refill slots. Native 200-event batch boundaries are preserved.

AGOP, signed-mean, rank-1 and diagonal controls share the same sixteen context gradients and singleton state/context changes. This isolates the scoring rule. Recency and random need much less computation. Native-singleton ranking has eight actual singleton-effect probes. The shared construction-stage time is not a fair per-method runtime benchmark. Exhaustive native selection and exact-state metric selection are expensive diagnostics only.

## Previous AGOP results
The prior 95.14% result used gradients through future updates into ONE node's initial 172-dimensional memory, fitted from multiple partner queries. This pilot instead uses the explained query's gradients at its current history boundary, across sixteen entirely past history contexts, on 896 affected memory rows. No future-response gradients are reused. The empirical AGOP rank is at most sixteen by construction; its spectrum is not evidence for a new low-dimensionality claim.

## MemExplainer
This is NOT its complete evaluation protocol. We have not run MemExplainer, TempME or TGNNExplainer here. Candidate panels keep all outside history fixed. Ratios such as 4/8 refer to this panel, not the whole past graph. Matching whole-history memory reconstruction, temporal-neighbor semantics, event support and budget denominators is required before a direct benchmark.

## Interpretation
Model weights are frozen. No target prediction is turned into a training label. Algorithm probes may query the explained model before selecting events, but only the frozen score function is used for selection; all nonsingleton evaluations follow the selection lock. Multiple queries share five anchors and one history boundary, so intervals are descriptive.

Direct read-context patches hold the full memory fixed while replacing timestamps and neighbors. Such mixed states need not be reachable from a natural history. They are internal surrogate components, not a claim of event-level causal decomposition. The exact-state diagnostic corrects BOTH state and read-context superposition; an improvement does not isolate which of those two was responsible.
