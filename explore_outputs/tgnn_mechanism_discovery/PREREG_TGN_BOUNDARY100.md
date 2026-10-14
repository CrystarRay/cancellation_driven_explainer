# TGN replication: sampling-gated historical dependency recomposition

Frozen on 2026-10-14 before any TGN boundary outcomes. This is a single bounded
cross-architecture replication on Wikipedia, not a memory-interference study.

## Selection and model

Reuse all 100 structurally selected TGAT Wikipedia target/root/candidate/displaced
tuples in `wikipedia_batch100_selection.json`, without outcome-based replacement.
Recompute every probe from the native recent-K finder and require exact agreement.
These targets were previously examined with TGAT, but not with the present TGN
boundary endpoint. This is a matched architecture comparison, not an independent
new population sample. Retain null, negative and small effects in the denominator.

Use the existing strictly loaded Wikipedia TGN checkpoint: graph_attention,
2 layers, K=10, 2 heads, dropout=0, frozen parameters. Query states are obtained
by baseline chronological replay with final weights, zero initialization, and
original event-ID batch boundaries of 200, stopping strictly before each target.
Within a target all conditions and masks use exactly the same materialized state.
No deletion or retiming is replayed into that state. This fixes a background
condition; no memory compensation/amplification endpoint is measured.

## Intervention and readout

Retime the same candidate event to b-3h, b-h, b+h, b+3h, using the existing TGAT
float32 probe construction. Each paired timestamp change must be exactly equal.
Crossing must swap only the intended root candidate/displaced pair; the opposite
root and both controls must retain sampled membership/path. Controls may alter
encoded times. Require control occurrence signatures excluding cutoff/time to
match across the complete TGN trace. Do not shrink the sample after observing
outcomes; a validity failure blocks the experiment and is reported.

Trace TGN's actual graph-attention recursion, which has no recursive source
self-branch. Verify every condition's full trace against real sampler calls.
The panel is the sorted union of all event IDs in the four baseline TGN traces,
with no Top-20 cap. It covers these traces, not the unrestricted historical stream.
For each event measure effect = baseline logit - masked logit. Mask AFTER recent-K
selection and do not backfill. Reuse the TGAT overlay and profile comparison code.

Primary: full-panel **non-boundary** effects, excluding candidate and displaced
event IDs, as in the TGAT fixed-window diagnostic. For each target compute
E = NL1(outside,inside) - max(NL1(outside_control,outside),
NL1(inside,inside_control)). NL1 = sum|a-b| / max(sum|a|+sum|b|,1e-12).

Transfer the original TGAT continuation gate without tuning:
1. fixed-seed 10,000-resample target-bootstrap median interval lower bound > 0;
2. at least 60% of targets have E > 0;
3. median E >= 0.10.

Report the signal and material-size gates separately. A positive but smaller
effect does not pass the registered full gate. Intervals describe this selected
sample; event-stream independence is not assumed.

Secondary: all-event panel, strictly retained intersection of crossing traces
minus the boundary pair, and retained events whose occurrence/path signatures
are unchanged. Report raw L1 effect-change and its maximum-control excess, all
four profile L1 norms, crossing/control NL1 and logit changes. These are sensitivity
analyses, not replacement primary endpoints. Empty subgroup readouts are kept as
zero vectors and their counts reported, never discarded or used for a new gate.

## Validity and execution

Tolerance 1e-6 for native/overlay/cached logit identities and state mutation.
Require native-vs-overlay no-op logits and exact sampler records per target;
cached fixed-state inference must match the native inference on all four natural
conditions and the first panel event's mask in all four conditions. Record
materialized-state and complete pending-message/state identities before/after.
Check no-backfill on actual sampler calls in every mask query.

First run the first 3 frozen hash ranks as engineering smoke cases. Then run all
100 unchanged ranks, with the same thresholds regardless of smoke outcomes.
Smoke results overlap with the full set; they are not an independent replication.
Reuse content-addressed baseline batch snapshots between runs only when the
config, inputs, implementation and model-source hashes match. Bound execution to
one CPU job, 2 hours per run, no training or sweeps. Preserve commands, source
hashes, environment, progress and per-case results. No claim of all-TGNN generality,
novelty, temporal-specificity or shared causal mechanism follows from this run.
