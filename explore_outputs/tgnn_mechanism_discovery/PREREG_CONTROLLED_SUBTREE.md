# Preregistration: Controlled Candidate-Subtree Recomposition

Date: 2026-10-13. Status: candidate-only mechanism experiment on the frozen
Wikipedia TGAT checkpoint. This document is frozen before inspecting controlled
factorial results.

## Question

Does a Top-k-admitted candidate reorganize historical dependence through its
lower-layer historical edge content, its lag encoding schedule, or the binding
between the two?

## Frozen scope

- Use the existing Wikipedia Batch-100 targets, checkpoint, K=10, two-layer
  TGAT, and fixed-window no-backfill deletion semantics.
- No retraining, parameter updates, vendor edits, or model-source changes.
- Only cases where both displaced-event and admitted-event candidate subtrees
  contain a full K-history are eligible for the primary analysis.
- The deletion panel excludes boundary events and every event ID occurring in
  either candidate subtree. Each retained deletion must leave both candidate
  packets numerically unchanged within 2e-6.

## Primary 2 x 2 intervention

At the admitted candidate's lower attention call, align slots by chronological
recency rank and evaluate:

1. recipient edge + recipient time (unaltered inside condition);
2. donor edge + recipient time;
3. recipient edge + donor time;
4. donor edge + donor time.

The lower mask/count remains fixed and identical. Wikipedia node inputs are
zero, but reconstruction is asserted only when source, sequence, and mask
tensors are observed equal.

The primary outcome is absolute reduction in normalized-L1 distance from the
outside deletion-effect profile. Content and time contrasts are reported
separately. Factorial interaction is computed on every raw deletion effect as
`DD - DR - RD + RR`; no interaction claim will be inferred solely from the
nonlinear normalized-L1 metric.

## Permutation falsification

For reverse, cyclic, and one seeded-random permutation:

- jointly permuting sequence, edge, time, and mask must leave the local state
  and final logit unchanged within 1e-6;
- permuting edge by `pi` must equal permuting time by `inverse(pi)`, because the
  two conditions contain the same unordered edge-time pairs;
- reverse edge-only permutation is carried through the safe deletion panel to
  measure the consequence of breaking the original content-lag binding.

These tests distinguish content-lag binding from meaningless tensor-slot order.

## Required gates

- Trace and self-patch identity errors <= 2e-6.
- Exactly one candidate-subtree patch in the expected four lower-layer calls,
  as enforced by the existing hook.
- Joint-permutation identity and edge/inverse-time equivalence <= 2e-6. This
  permits float32 accumulation-order noise while remaining far below the
  behavioral effect scale.
- Full donor reconstruction <= 2e-6 whenever its observed preconditions hold.
- Candidate packets remain unchanged for all retained deletion events.
- Frozen checkpoint and vendored implementation remain unmodified.

## Interpretation boundary

These hybrid activations may be off-manifold. Time intervention patches encoded
lags at one lower attention call; it does not change timestamps or recursive
sampling. Equal/full-K eligibility can induce selection bias and its coverage
must be reported. Results are Wikipedia/checkpoint-specific until replicated.

Randomized history-count interventions are intentionally deferred until this
factorial and its algebraic gates pass; count removal cannot be described as a
pure count effect without averaging over event composition.

## Numerical amendment before behavioral output was written

The first 100-case execution aborted without writing a result when one
edge/inverse-time deleted-condition logit differed by `2.3841858e-6`, slightly
above the frozen `2e-6` tolerance. A single-thread rerun produced the same
float32-sized discrepancy on another case, ruling out thread scheduling as the
fix. This is an accumulation-order effect of algebraically equivalent unordered
edge-time pairs, not a structural packet mismatch.

Before any 100-case behavioral output was available, the execution safety
tolerance was amended once to `1e-5`. Every per-case error and the count passing
the original `2e-6` threshold remain mandatory outputs. Conclusions require
binding-mismatch behavioral distances to be materially larger than both the
observed numerical null and `1e-5`; the original threshold sensitivity will be
reported rather than overwritten. Deleted conditions now also receive the
joint-permutation identity check for every frozen permutation.
