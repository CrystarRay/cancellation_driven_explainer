# Follow-up: affine packet × query factorial

Frozen 2026-10-16 after WHY_QUERY_PATHS_REPORT first-round results, before this
follow-up's affine-factorial outputs. This is an explicitly post-first-round,
candidate-only exploratory follow-up, not an original preregistered endpoint.

Question: does packet × full-query nonadditivity persist under a single affine
final decoder, or could the observed factorial be entirely introduced by the
final decoder?

Anchor: completed `why_query_paths_{wikipedia,reddit}20.json`, the corresponding
full-panel100 inputs, checkpoints and archived diagnostic source. Use exactly
the same first 20 cases and same non-boundary no-backfill panels per dataset.
Budget: one additional pass through these 40 cases, no new targets, training,
search, parameter tuning, or TGN expansion.

Capture natural outside/inside top-root states and decoder embeddings again.
Use the previous outside-unmasked affine decoder for every history, deletion
and hybrid in a case. Compute actual and affine deletion effects for inside,
packet, full query, and packet+query; the unchanged other-endpoint embedding is
always that of the recipient under its matched deletion condition.

For each event compute signed I = E_packet+query - E_packet - E_query + E_inside
under both the actual and common affine decoder. Retain exact residual
I_actual-I_affine, L1 norms and cosine, without calling norm ratios percentages
or assuming additive mechanisms. Summarize per-target L1 and descriptive
10,000-bootstrap median intervals using the same fixed seed.

Require natural logits, actual hybrid effects, natural affine effects and actual
factorial to agree with the frozen first-round artifacts within 1e-5. Reconstruct
the offline natural path and self-transplants at baseline and each mask with
the same tolerance. Abort, retain partial output and report failures.

An affine-factorial L1 above 1e-4 in at least 16/20 cases per setting is the
predeclared operational evidence for upstream nonadditivity in this diagnostic.
The 1e-4 floor is a numerical decision rule, not an uncertainty bound or a
statement of predictive importance. Below this threshold, retain inconclusive
or decoder-dependent results; do not adjust the floor. No claim about whether
upstream interactions arise in softmax, LayerNorm, merger or earlier recursion.

Keep frozen original outputs intact. Hash both sources, input, protocol,
reference results and config; use the same assets and environment. A successful
result narrows where an interaction can be generated but still does not give a
natural necessary mechanism or prospective strong/weak/disappearance law.
