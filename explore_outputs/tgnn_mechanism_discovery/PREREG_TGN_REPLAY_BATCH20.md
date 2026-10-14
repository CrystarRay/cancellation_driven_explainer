# Preregistration: TGN Wikipedia memory-replay Batch-20 pilot

Date: 2026-10-13. Frozen before model outcomes are computed.

## Question

When a recent, currently visible historical event is deleted, does propagating
that deletion through TGN's chronological memory updates compensate for,
amplify, reverse, or leave unchanged the effect obtained with Frozen Memory?

This is a TGN memory-mechanism pilot. It is separate from the TGAT Sampling
Cliff estimand and does not use an explainer or Operation-Aware components.

## Frozen model and replay world

- Wikipedia TGN checkpoint with strict state-dict loading.
- Final learned parameters are frozen; no training or parameter updates.
- Memory is initialized to zero and rebuilt chronologically under final frozen
  weights. The checkpoint's saved training-time memory is not used.
- Two graph-attention layers, K=10, two heads.
- Replay uses original event-ID batches of 200 with memory update at batch
  start. Deletion never shifts another event across a batch boundary.

## Outcome-blind structural selection

1. Screen targets in the final 15% of the chronological stream.
2. For each target, inspect the K=10 first-hop temporal neighborhood of both
   query endpoints without running the model.
3. Choose the most recent visible event across the two endpoints, breaking an
   exact tie by event ID and then source before destination.
4. Require target-event minus dropped-event ID at most 5,000.
5. Retain at most one case per selected endpoint context.
6. Rank cases by SHA256 of seed, dataset, target ID, and dropped-event ID; take
   the first 20. No prediction, memory, or intervention outcome enters selection.

The generated manifest is frozen before the batch run and must recompute
exactly at execution time.

## Conditions and contrasts

For every case:

1. Original chronological replay with original neighborhood.
2. Frozen Memory deletion: restore original target-time replay state and remove
   the event only from recursive neighborhood lookup.
3. Chronological Replay deletion: restore the original snapshot immediately
   before the deletion event's original batch, remove the event from both the
   neighborhood and event stream, and replay the suffix to the target.

Reported contrasts are the Frozen neighborhood effect, total chronological
deletion effect, and Memory Replay increment (Chronological minus Frozen).

At absolute tolerance 1e-6, cases are classified as:

- compensation: total deletion magnitude is smaller than Frozen magnitude;
- amplification: total magnitude is larger;
- direction reversal: total and Frozen effects have opposite signs;
- memory neutral: Memory Replay increment is effectively zero;
- neighborhood null or approximately equal magnitude where applicable.

Classification is descriptive; the 20-case pilot has no confirmatory
prevalence threshold. Expansion to 100 is prepared only if all identity gates
pass and the classes/effect magnitudes are not dominated by numerical noise.

## Snapshot acceleration and identity gates

Only outcome-blind original-history snapshots at required original batch
boundaries are cached. Each case restores a pre-target snapshot for the short
baseline suffix and a pre-deletion snapshot for the counterfactual suffix.

Required per-case errors, all at most 1e-6:

- replaying an unchanged suffix from the pre-deletion snapshot reproduces the
  baseline target logit;
- its memory, last-update vector, and pending messages reproduce baseline;
- prediction with updates forbidden does not mutate memory;
- switching only the neighborhood finder leaves materialized memory unchanged.

Any gate failure invalidates the batch. All 20 cases, signs, categories, and
state changes are reported without filtering.
