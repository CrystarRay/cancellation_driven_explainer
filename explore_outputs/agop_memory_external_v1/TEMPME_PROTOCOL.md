# TempME conditional-panel pilot (fixed before training)

The official repository has no local trained TempME weights. The native TempME
TGN uses a different attention implementation from this checkpoint. Therefore
train the official TempME motif network against the frozen existing host with
a disclosed attention-weight interface adapter; label this TempME-adapted.

- Past-only training boundary: immediately before row 134000, initial cached
  memory. 128 training pairs and 32 validation pairs, half historical positive
  pairs from the last 2000 past rows and half sampled historical nonneighbors.
  Seed 20261103. Exclude the five evaluation anchors as endpoints. This is a
  small training pilot, not the published full-data training budget.
- 30 epochs; Adam lr=.001, beta=.5, prior_p=.3, temperature=.07, hidden=64,
  output=40, dropout=.1. Save every epoch; choose lowest validation loss, never
  use the twenty evaluation outcomes. One seed, CPU one thread.
- Official 3-event motif generator, 10 recent first-hop events matching host,
  3 second-step samples. Original 12 motif category mapping and event-position
  occurrence counts. Estimate empirical null prior from time-shuffled past
  history and past-only training roots; align categories by motif identity.
- Official TempME neural model, concrete Bernoulli sampler and KL regularizer.
  BCE to the frozen model's predicted class plus beta times endpoint KL losses.
  Per-pair batches (the original shared source KL term is duplicated across a
  positive/negative pair; here each query includes both endpoints).
- Motif-to-event scores use max over motif occurrences as in official code.
  For the host adapter, combine endpoint scores by max for repeated event IDs;
  multiply attention weights after softmax via the equivalent projected-value
  multiplication. Memory fixed during explainer training, as in readout masking.
  Native fully-masked derivative convention inherited; no backbone updates.
- At evaluation rank the same eight candidates, deterministic event-ID tie
  break; absent events get zero. Apply actual retained-history replay for final
  fidelity, including memory and neighbor removal, exactly as other methods.

Check all-one adapter output identity, directional finite differences for mask
gradients, unchanged backbone weights, finite training, train/test separation,
and actual native evaluation. Disclose motif coverage and limits on strong
baseline claims due to the reduced training protocol and single seed.
