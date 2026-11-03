# AGOP-change versus native removal effects: cached diagnostic

User requested the previously proposed diagnostic. Scope: controlled functions
and the existing 20-query Wikipedia/TGAT cache only. No training, target or
benchmark expansion, selection-rule tuning, or new native model calls.
Operationally lock this protocol and script before computing diagnostic metrics.
All underlying native outputs and earlier selection outcomes were already
inspected; this is descriptive development analysis, not independent testing.

## Event signal

Use the same first 16 probability contexts per query. For retained state S,
use the aligned matrix M_S=E[g_S g_S^T], where
g_S(m)=s*grad F(s*m). F is the exact multilinear extension of cached native
logits; event-gate coordinates and fixed background are unchanged.

For each i in S compare

    score_i(S) = ||M_S-M_(S-i)||_F / max(||M_S||_F, 1e-15)
    effect_i(S) = |f(S)-f(S-i)|.

The score measures averaged sensitivity change; the effect is a finite native
removal in one binary history. Primary analysis is S=all 8 events: 8 observations
per query, 160 total, with Spearman rank correlations computed WITHIN each query.
Do not present a pooled 160-point correlation as query-independent evidence.

Secondary context analysis uses every retained state of size 6 or 4: respectively
28 and 70 states/query. Compute within-state correlations, then average states
within a query. Bootstrap queries, never individual event/state observations.
States with constant scores or effects have undefined correlation: exclude
those correlations and report their counts; do not silently assign zero.

Matched contextual-sensitivity reference: sqrt((M_S)_ii), using the same
gradients. Compare its mean within-query correlation with AGOP-change.
For deletion decisions also report the regret of removing the lowest-score
event: effect of that event minus the smallest available actual removal effect.
Tie-breaking uses ascending event coordinates for both signals.

For a structural check decompose squared matrix difference into (a) the removed
event's row/column, forced to zero by the gate definition, and (b) changes in
remaining rows/columns. Report the mean fraction from (a), excluding zero
differences with their count disclosed. This is a definition-level decomposition,
not proof of a causal mechanism.

## Greedy-objective diagnostic

Reuse all 6 recorded delta_greedy steps/query. At each step compare the saved
full-reference matrix-distance scores for all available removals with their
actual absolute output error RELATIVE TO THE ORIGINAL FULL HISTORY. Compute
within-step Spearman correlations and one-step regret of the chosen removal
against the best actual-error removal among the SAME proposals. Report query-
averaged summaries and all step-level results. This separates local objective
alignment from the final subset outcome without introducing a new selector.

## Controlled functions, fixed before execution

1. Positive linear function: correct sensitivity ordering; irrelevant event
   has exactly zero score and effect.
2. Opposing linear effects: accurate single-event sensitivity ordering can
   coexist with poor retained-set selection due to cancellation. Report the
   subset chosen by single-event ranking and the actual best size-1 subset.
3. Context-dependent term 10*b0*(1-b1)+b2: at the all-present history, removing
   b0 has zero effect even though it can greatly change averaged sensitivity.
   Compare its score with the nonzero-effect b2 event. This checks rank reversal.
4. Negate the preceding function: matrices and matrix-change scores are unchanged
   while signed effects reverse. This establishes sign blindness, not failure
   to predict absolute effects by itself.

Use 16 contexts Uniform([0.1,0.9]) with seed 20261027 for these analytic examples.
Check known derivatives/effects and the exact matrix decomposition numerically.
Ordinary gradients of this multilinear extension at binary histories equal
native leave-one-out effects algebraically. Use that as a consistency check,
NEVER as an independently predictive baseline or evidence of model quality.

## Reporting, budget and stopping

Report mean within-query Spearman coefficients and descriptive query-bootstrap
95% intervals (5000 resamples, seed 20261027). Report paired differences against
the contextual RMS-gradient reference, full/6/4-state counts, one-step regrets,
undefined counts, the forced-row fraction, toy counterexamples and native-cache
provenance. Include per-query/per-state/per-event ledgers and a standalone plot.
Do not tune scores or split thresholds based on correlations. Avoid a binary
claim that this analysis uniquely distinguishes signal failure from search
failure: both may contribute and prior target reuse limits inference.

At most 219 aligned matrices/query (states of sizes 8,7,6,5,4,3), 4380 total,
16 expectation gradients/matrix plus 1980 binary-boundary gradient consistency
checks (one per state); no new native predictions. Reuse passing parent
audits and verify artifact/source hashes and existing full matrices/event scores.
Stop after diagnostic reporting. Preserve prior studies and failed evidence.
