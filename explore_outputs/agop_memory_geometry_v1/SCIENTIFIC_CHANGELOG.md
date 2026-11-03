# Scientific change record

The user approved the memory-geometry plan and then authorized execution.
Anchor: old-camel@a992fd29c32f3b3c040c8c67c771d6f3d9c29e53, released Wikipedia TGN
checkpoint SHA256 33bb45cbfd1d4f2fd8baefe54815b016819a101229887360a9f289725ce86fcf.

1. Change of scientific question relative to the earlier event-gate work:
   differentiate multiple future candidate-link logits with respect to the
   same anchor node's initial 172-dimensional memory. Average across fitting
   partners and update horizons; evaluate on disjoint partner IDs. This studies
   local task-sensitive state directions, not structural event deletion.
2. Reconstruct initial state from zero with fixed final weights through event
   134000, in native batches of 200. This is not the historical training-time
   state produced by changing weights. Freeze the event stream, batching,
   update-at-end semantics, last-message aggregation and neighbor sampling.
3. Implement out-of-place differentiable state replacement. Skip attention
   embeddings only in memory-update calls where the native model's raw messages
   explicitly do not use those embeddings. Verify against full native updates.
4. Inherit the earlier FullMaskGradient v2 finite-precision derivative
   convention only after requalifying it in memory coordinates. Forward values
   remain native; the convention is not vanilla mathematical autograd. Preserve
   vanilla gradient measurements in SMOKE.json and QUALIFICATION.json.
5. Structural-only selection: 14 eligible nodes, fixed random order, one
   excluded smoke node and five main nodes. Select all partner IDs and PCA
   sample nodes before gradients. H16 is reserved for temporal transfer, except
   predeclared numerical engineering checks on fitting partner IDs.
6. After the excluded smoke, freeze step sizes, numerical tolerances, rank8
   primary endpoint, controls, diagnostic sample sizes and CPU/memory budget in
   NUMERICAL_PROTOCOL.json. No main-case replacement or outcome-based tuning.
7. First fitting attempt failed JSON serialization after the first node. Retain
   its unused cache/log/source; convert the degeneracy flag to Python bool and
   restart fitting. SOURCE_AMENDMENT.md and SOURCE_LOCK_v2.json document this
   engineering-only edit. No held-out gradients had been accessed.
8. Save all fitting caches/subspaces and their hashes before starting held-out
   gradient collection. Main rank remains8; ranks1/4/16, per-horizon behavior,
   bootstrap stability and finite interventions are diagnostics.

No training, checkpoint selection, event deletion, benchmark expansion, tracked
source changes, causal explanation claim or novelty claim is part of this run.
