# Scientific change log

- User explicitly requested the proposed diagnostic of whether AGOP-change
  scores predict actual event-removal effects, using the cache and controlled
  examples rather than expanding the benchmark.
- No original score, selector, context distribution, candidate panel, checkpoint
  or evaluation output is modified. This is analysis of existing evidence.
- Primary: within-query ranking of the 8 single-event removals in the full
  history. Secondary: every size-6 and size-4 retained state, with states averaged
  within queries. Correlations are never treated as independent event samples.
- Contextual RMS gradient is a matched reference. Boundary gradients of the
  multilinear function exactly equal native leave-one-out differences by
  construction; their agreement is an algebraic check, not a benchmark win.
- The matrix-change norm is decomposed into the removed coordinate's forced
  row/column change versus changes among remaining coordinates. This reports
  what the definition measures; it does not establish a unique mechanism.
- Existing greedy proposals are checked against finite total prediction error
  to distinguish objective ranking from final subset quality. No oracle-assisted
  candidate is returned or compared as a deployable selector.
- Fixed analytic examples demonstrate correct positive-linear ranking,
  cancellation in subsets, context-averaging rank reversal and sign blindness.
- Analysis code and protocol are locked before execution. Parent hashes and
  audits are checked; prior matrices and single-event scores must reproduce.
  All development evidence and undefined correlations are retained and disclosed.
