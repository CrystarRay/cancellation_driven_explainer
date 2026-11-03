# Fresh-query check: does squaring add value?

**Predefined next-stage signal: met.** Twenty new fixed queries, same Wikipedia/TGAT checkpoint and direct gate/evaluator settings. All target IDs are disjoint from development and the schema-recovered exclusion inventory.

The primary AGOP candidate was selected from the earlier development result. Its new-target scores and comparisons were fixed before new outputs were measured. The original gradient uses one backward pass; each contextual method uses the same 16 gradients.

| Method | Mean Spearman [95% interval] | Remove 10% | Remove 25% | Remove 50% |
|---|---:|---:|---:|---:|
| gradient | 0.8050 [0.7646, 0.8443] | 1.6293 | 2.1773 | 2.9560 |
| mean_gradient | 0.7969 [0.7532, 0.8377] | 1.8142 | 2.3016 | 2.6162 |
| mean_abs_gradient | 0.8229 [0.7777, 0.8640] | 1.7859 | 2.6420 | 3.0704 |
| agop_diagonal | 0.8276 [0.7819, 0.8684] | 1.9339 | 2.6198 | 3.0261 |

Spearman measures event-order agreement with absolute native singleton-removal effects, not prediction accuracy. Joint-removal curves are secondary and can reflect cancellation.

## Paired AGOP differences

- Versus gradient: 0.02259, query-bootstrap 95% interval [0.00440, 0.04160].
- Versus mean_abs_gradient: 0.00464, query-bootstrap 95% interval [0.00221, 0.00737].
- Versus mean_gradient: 0.03070, query-bootstrap 95% interval [0.01796, 0.04465].

AGOP diagonal is mean(g_i^2); the matched magnitude control is mean(|g_i|); mean_gradient is |mean(g_i)|. All use the same points in [0.9,1.1], and no variance/rank/seed was tuned. The signal requires improvement over both the one-gradient and mean-absolute-gradient controls.

## Provenance, checks and cost

Inventoried 419 plan/selection/target/manifest files, conservatively excluded 5779 recovered IDs, and selected targets structurally before scoring. Inventory is schema-based: absence from every historical artifact is not guaranteed. No overlap with the 20 AGOP development queries.
All-one maximum native error 0; 40/40 directional checks passed, 0 needing the predefined smaller-step checks. Verified 240 ranked native selections. Replayed all 1061 histories with maximum difference 0.
420 gated forwards, 340 backwards, plus 20 native scoring baselines; 1061 native evaluation forwards and the same count for replay. Scoring/evaluation took 6.07/9.69s. Original-gradient time 0.34s; shared 16-gradient estimation 4.78s.
Do not interpret a difference from the original 0.83 development mean as method improvement: these are different queries. This is a narrowly frozen new-query check, not a multi-model benchmark, official temporal-explainer comparison, causal explanation, or verified novelty. No follow-up sweep or additional targets were run.
