# Preregistration: TGN chronological replay pipeline smoke

Date: 2026-10-13. Frozen before running the real-checkpoint smoke.

## Purpose and non-claim

This is an implementation-validity experiment, not a prevalence test and not
evidence that the TGAT sampling phenomenon generalizes to TGN. It tests whether
the repository can cleanly separate a deleted event's neighborhood path from
its accumulated memory path under deterministic chronological replay.

## Frozen case and assets

- Dataset: Wikipedia, using the existing one-based event and feature assets.
- Model: frozen QIEA/T-GNNExplainer TGN checkpoint, strict state-dict load.
- Target event: 1000.
- Deleted event: 993, selected structurally as the most recent prior event of
  the same endpoint pair; no model output was inspected.
- Two graph-attention layers, K=10, two heads, replay batch size 200.
- Final learned weights are frozen. Checkpoint memory is discarded and memory
  is rebuilt from all-zero state under the final weights.
- Original event-ID batch boundaries remain fixed when event 993 is omitted.

The all-zero replay world is a controlled intervention estimand. It is not
claimed to reconstruct the checkpoint's saved training-time memory, which was
created while weights changed during optimization.

## Conditions

1. Original chronological replay and original neighborhood.
2. Frozen Memory deletion: restore original replay memory, remove event 993
   from the neighborhood finder, and do not replay memory.
3. Chronological Replay deletion: remove event 993 from the neighborhood and
   from the event stream, then replay events 1..999 from zero memory.

The Frozen-to-Chronological logit contrast isolates the additional consequence
of propagating the deletion through subsequent memory updates within this
controlled replay world. It is not an event attribution score.

## Required validity gates

All errors must be at most 1e-6:

- two independent no-op replays yield the same target logit;
- their raw memory, last-update vector, and pending messages match;
- restoring a memory snapshot reproduces the original logit;
- prediction with memory updates forbidden does not mutate memory;
- switching only the neighbor finder in Frozen Memory leaves materialized
  memory unchanged.

Any failed gate invalidates the intervention result. Regardless of the effect
sign, the smoke only authorizes a larger preregistered TGN study if all gates
pass.
