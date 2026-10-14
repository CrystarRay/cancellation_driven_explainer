# TGN Wikipedia chronological-memory Batch-20 report

Date: 2026-10-13. This run follows
`PREREG_TGN_REPLAY_BATCH20.md`. The frozen selection manifest hash is
`012a58fecc623e85486bb6f66beb54cde780e83879a0dbfa429c215319f0f914`.

## Validity and coverage

- 23,622 test-period targets were screened structurally.
- 22,994 passed the visible-history and event-gap rules.
- 1,992 distinct endpoint contexts were eligible.
- SHA256 priority selected 20 cases without model outcomes.
- All 20 cases completed; no case was filtered after inference.
- All suffix-replay, full memory-state, pending-message, Frozen Memory, and
  prediction-nonmutation gate errors were exactly zero at tolerance 1e-6.
- Twenty-two original batch-boundary snapshots were materialized and reused;
  no case replayed the full history independently.

## Results

| Descriptive category | Cases |
|---|---:|
| Compensation | 10/20 |
| Amplification | 6/20 |
| Direction reversal | 2/20 |
| Frozen-neighborhood null, chronological non-null | 2/20 |

The median Frozen-neighborhood effect was -0.475 logit and the median total
chronological deletion effect was -0.499. The signed Memory Replay increment
had median +0.023, but its sign was heterogeneous: 11 positive and 9 negative.
Its median absolute magnitude was 0.195 logit; a deterministic 20,000-resample
bootstrap interval for that descriptive median was [0.099, 0.288]. All 20
increments exceeded the 1e-6 numerical tolerance.

The two Frozen-neighborhood-null cases are important controls. Removing the
event from recursive neighborhood lookup changed the logit by less than 1e-6,
but chronological deletion changed it by -0.321 and +0.592 respectively. Thus
the replay contrast is not merely numerical correction of the neighborhood
intervention.

Every deletion changed materialized memory for exactly two nodes in this
selection. That boundary is expected for many cases because selection chooses
the most recent visible interaction of a query endpoint: there may be no later
interaction through which its altered state can propagate before the query.
Consequently, this pilot diagnoses how the same event enters the prediction
through the neighborhood and memory pathways; it does not yet establish
multi-event downstream compensation.

## Mechanistic interpretation

The pilot rejects a simple universal statement that chronological replay
always weakens deletion effects. Instead it supports a stronger behavioral
candidate:

> A historical event can reach a TGN prediction simultaneously through the
> sampled-neighborhood path and the mutable-memory path, and these paths can
> interfere constructively, destructively, or with opposite signs.

`Memory Compensation` is one common regime (10/20), not the whole phenomenon.
`Memory–Neighborhood Interference` is therefore the more faithful working
name. Two direction reversals show why Frozen Memory can produce not only the
wrong magnitude but the wrong sign for a historical intervention.

This remains a Wikipedia/checkpoint-specific pilot. The signed median near
zero does not mean memory is unimportant: opposite directions cancel, while
the absolute increments are substantial. The 20 pilot cases are discovery
cases and must not be presented as an independent confirmatory prevalence
sample.

## Expansion decision

Expansion is warranted because all validity gates passed, 20/20 cases had a
non-numerical Memory Replay increment, and all four preregistered behavioral
regimes appeared. A 100-case manifest is prepared with the original 20 as the
discovery prefix and ranks 21–100 treated as the prospective holdout.

Raw result: `results/tgn_replay_batch20.json`.
