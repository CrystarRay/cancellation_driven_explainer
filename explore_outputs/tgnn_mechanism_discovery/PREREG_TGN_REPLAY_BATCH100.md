# Preregistration: TGN Wikipedia Memory–Neighborhood Interference Batch-100

Date: 2026-10-13. Registered after the Batch-20 pilot and before any outcomes
for selection ranks 21–100 are computed.

## Candidate phenomenon

A historical event can influence a frozen TGN through both recursive temporal
neighborhood aggregation and mutable node memory. Chronological deletion may
therefore compensate for, amplify, or reverse the corresponding Frozen Memory
effect. We call this candidate behavior Memory–Neighborhood Interference.

The first 20 SHA256-ranked cases are the completed discovery pilot. The
prospective primary set is the next 80 cases, ranks 21–100. All-100 results are
reported for precision but are not called an independent replication.

## Frozen protocol

The model, zero-memory/final-weight replay estimand, batch size 200, K=10,
selection rule, maximum event gap 5,000, interventions, identity tolerance,
and descriptive classification rules are unchanged from Batch-20. The first
100 SHA256-ranked, context-diverse structurally eligible cases are frozen
without inference outcomes.

Snapshots are cached only at required original batch boundaries. Every result
must satisfy unchanged-suffix logit and full-state identity, prediction
nonmutation, and Frozen-materialized-memory identity within 1e-6. Any failure
invalidates the batch; no failed case is replaced.

## Prospective endpoints and decision rule

On ranks 21–100:

- Primary magnitude: absolute Memory Replay increment.
- Primary prevalence: fraction with absolute increment greater than 0.01
  logit, a materiality threshold over four orders of magnitude above the
  numerical gate.
- The phenomenon is considered stable enough for cross-dataset work if at
  least 60/80 holdout cases exceed 0.01 and the bootstrap 95% interval for the
  median absolute increment is strictly above 0.05.
- Compensation, amplification, direction reversal, neighborhood-null, signs,
  raw effects, event gaps, and changed-node counts are always reported.
- Heterogeneous interference is supported if both compensation and
  amplification occur in at least 10% of holdout cases. Direction reversal is
  exploratory and has no minimum prevalence threshold.

The thresholds are informed by the discovery pilot and therefore apply only
to the prospective 80. Failure narrows the claim; it does not authorize
retuning the thresholds or choosing a different case subset.
