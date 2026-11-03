# Execution qualification notes

Before any comparative fidelity outcomes:

- The initial random-weight smoke verified exact attribution/native forward agreement, but its post-padding conservation assertion failed. The original pipeline removes event ID0. Later checks record contribution sums both before and after that unchanged removal; the failed smoke is preserved.
- The first memory shortcut audit compared dictionary key sets too strictly: the full forward creates empty defaultdict queues for every node, while the shortcut touches only active nodes. The audit now compares all nonempty queues and their contents, plus exact memory and update timestamps. No model logic changed.
- The first full tracing attempt recomputed GRU attribution for thousands of unchanged pending messages every batch and exceeded60GiB process RAM. It was interrupted before any query result. The integration now memoizes unchanged node/message attribution and calls the same original updater for changed nodes. At the second traced batch, compare every current cached attribution record against the complete original full-forward calculation. Memory and pending-message states must match exactly; attribution tolerance1e-8. This is execution caching, not a change to any LRP/backtracking rule.
- Target topology attribution is computed as one batch, followed by the original per-target body, matching the official script's structure.
