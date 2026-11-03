# Numerical qualification before memory geometry

The accepted PLAN.md governs the scientific question. Phase one uses one
structurally selected smoke node, excluded from the five main cases. Select all
nodes and partners before gradients. Dataset Wikipedia, fixed released TGN,
original batches of 200, update-at-end, last-message aggregator, identity raw
message function, original GRU, two attention layers and recent10 sampling.

The functional replay calls the original get_raw_messages, message aggregator,
message function and GRU. It replaces state mutation by out-of-place index_copy.
The released model explicitly uses memory, not computed embeddings, in both
source and destination raw messages. Thus replay may omit unused attention
embeddings when updating memory. This equivalence is checked against the full
unmodified compute_temporal_embeddings on six prefix batches and every smoke
future batch, with exact memory/timestamp agreement required. Predictions
always use the original get_prob path, one query per call; no vectorized-query
semantics change (the native masking code depends on batching).

All reference finite differences use native-valued forwards with no derivative
correction. The inherited FullMaskGradient v2 convention may be used only after
new memory-coordinate qualification; retain vanilla-autograd measurements too.
The convention freezes q/k derivatives of fully masked float32 rows while
retaining native values, and is not vanilla mathematical autograd.

Smoke records fixed central-difference scales 0.001,0.0003,0.0001,0.00003 times
max(1, ||s0||). Inspect coordinate-largest and fixed random directions at horizons
1,2,4,8,16 and fixed fit-partner indices 0 and32. Qualification thresholds and
the final scheme must be frozen before any main-case geometry is examined.
If tiny sensitivities cannot be resolved above float32 forward noise, report
them as unidentifiable rather than evidence of a validated zero derivative.

The prefix is reconstructed from zero under frozen weights. This is not replay
of original training-time weights. Original saved evaluation memory is not used
as the starting history. Other nodes' initial memory is fixed while all nodes
continue updating and may receive propagated perturbations.

Engineering/test outputs and subsequent source locks remain in this directory.
No changes to tracked model or replay source are authorized by this adapter.
