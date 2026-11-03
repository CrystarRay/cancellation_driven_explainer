# Full empirical AGOP for joint event selection

The full n-by-n empirical AGOP is now used directly in a set objective, `1_S.T @ G @ 1_S`, retaining all off-diagonal entries. Each estimate still uses 16 cached gradients and therefore has rank at most 16. This is a four-setting diagnostic on the existing 20 queries per setting, not a fresh validation cohort.

**Result:** at the primary 25% budget, full AGOP has a lower mean deletion effect than diagonal AGOP in all four settings. Only the Reddit/TGAT diagonal contrast excludes zero in its confidence interval; the other three are unresolved. Full AGOP loses to recency in every setting, with all four family-adjusted intervals below zero. The tested full-matrix selector therefore does not support the proposed improvement.

Full AGOP has a slightly higher mean than single-gradient joint selection in all four settings, but none of those nominal 95% intervals excludes zero. The pooled set-score diagnostic also ranks native removal effects less well with full AGOP than with diagonal scoring in all four settings at 25%. This is evidence of a limitation in this surrogate-to-removal mapping, not proof of its cause or rejection of every full-AGOP approach.

**Metric:** mean absolute native logit change after deleting the stated fraction of candidate events. Higher means a larger prediction perturbation. These numbers are not the previous approximately 0.83 Spearman scores, accuracy, or probability percentage points.

**TGN\*:** cached gradients use the previously disclosed fully masked-row derivative correction. Native forwards remain unchanged and released earlier memory is fixed. New evaluation and independent replay use the unmodified model, with no correction active.

## Primary result: delete 25%

| Method | Wikipedia / TGAT | Reddit / TGAT | Wikipedia / TGN* | Reddit / TGN* |
|---|---:|---:|---:|---:|
| Full AGOP joint | 2.2918 | 2.5134 | 1.5015 | 4.9807 |
| AGOP diagonal | 2.7423 | 5.6300 | 1.6245 | 5.6573 |
| Mean absolute gradient | 2.7671 | 5.5886 | 1.6593 | 5.3472 |
| Single gradient joint | 2.2446 | 1.9891 | 1.3823 | 4.9215 |
| Single gradient top-k | 2.9110 | 4.3747 | 1.4659 | 5.8211 |
| Recency | 4.5023 | 8.3697 | 3.0437 | 7.3865 |
| Absolute mean gradient | 2.5137 | 5.2470 | 1.5178 | 5.7628 |
| AGOP rank-2 per-event | 2.6242 | 5.6936 | 1.5571 | 5.5754 |
| Integrated Gradients (64) | 2.7527 | 6.6481 | 1.4876 | 5.5424 |
| Attention sum | 2.2841 | 4.7529 | 1.2528 | 3.4427 |
| Random (32 average) | 0.9009 | 0.7893 | 0.5410 | 0.9649 |

## Paired primary contrasts

Full AGOP minus each comparator at 25%. Paired query bootstrap, 10000 resamples, seed20261027. Family intervals use 99.375% per contrast for the eight planned comparisons. Context seeds are averaged within query. The intervals do not remove the exploratory nature of these reused cohorts.

| Setting | Comparator | Difference | 95% interval | Family interval | Wins/ties/losses |
|---|---|---:|---|---|---|
| Wikipedia / TGAT | AGOP diagonal | -0.4505 | [-1.2101, +0.3140] | [-1.5270, +0.6175] | 7/0/13 |
| Wikipedia / TGAT | Recency | -2.2105 | [-3.3397, -1.1446] | [-3.7519, -0.7498] | 4/0/16 |
| Reddit / TGAT | AGOP diagonal | -3.1167 | [-4.5235, -1.6937] | [-5.0596, -1.1363] | 4/0/16 |
| Reddit / TGAT | Recency | -5.8563 | [-7.6078, -4.1476] | [-8.2876, -3.4216] | 2/0/18 |
| Wikipedia / TGN* | AGOP diagonal | -0.1230 | [-0.7447, +0.4837] | [-1.0062, +0.7022] | 10/0/10 |
| Wikipedia / TGN* | Recency | -1.5422 | [-2.2889, -0.8928] | [-2.6463, -0.6889] | 2/0/18 |
| Reddit / TGN* | AGOP diagonal | -0.6766 | [-1.7438, +0.3974] | [-2.1521, +0.7921] | 8/1/11 |
| Reddit / TGN* | Recency | -2.4058 | [-3.6159, -1.2387] | [-4.0499, -0.8181] | 5/0/15 |

## Single-gradient joint control

Both joint selectors use the same four deterministic starts and at most 20 best-improvement swaps per start. For the single-gradient objective `(sum g_i)^2`, the positive/negative signed-gradient starts contain the exact optimum, checked analytically. Full AGOP has no global-optimality guarantee. The control costs one backward versus 16 per AGOP estimate; both are taken from cache in this run.

| Setting | Full minus single-gradient joint | Nominal 95% interval | Wins/ties/losses |
|---|---:|---|---|
| Wikipedia / TGAT | +0.0472 | [-0.4632, +0.5979] | 6/5/9 |
| Reddit / TGAT | +0.5243 | [-3.873e-05, +1.2729] | 13/1/6 |
| Wikipedia / TGN* | +0.1191 | [-0.2350, +0.4634] | 12/2/6 |
| Reddit / TGN* | +0.0593 | [-0.0634, +0.2281] | 9/2/9 |

## All budgets and all eleven selectors

Each budget is solved independently; selected sets need not be nested. Original candidate support and ascending-event-ID ties are retained. Older events outside that support do not refill sampler slots.

### Wikipedia / TGAT

| Method | Delete 10% | Delete 25% | Delete 50% |
|---|---:|---:|---:|
| Full AGOP joint | 2.1150 | 2.2918 | 2.2084 |
| AGOP diagonal | 2.0444 | 2.7423 | 3.4360 |
| Mean absolute gradient | 1.9994 | 2.7671 | 3.5847 |
| Single gradient joint | 1.9802 | 2.2446 | 2.1199 |
| Single gradient top-k | 1.8332 | 2.9110 | 3.2620 |
| Recency | 3.0389 | 4.5023 | 5.2915 |
| Absolute mean gradient | 1.6124 | 2.5137 | 3.4613 |
| AGOP rank-2 per-event | 1.9573 | 2.6242 | 3.7296 |
| Integrated Gradients (64) | 2.2586 | 2.7527 | 4.4611 |
| Attention sum | 1.6755 | 2.2841 | 3.3257 |
| Random (32 average) | 0.5120 | 0.9009 | 1.6015 |

### Reddit / TGAT

| Method | Delete 10% | Delete 25% | Delete 50% |
|---|---:|---:|---:|
| Full AGOP joint | 1.8401 | 2.5134 | 2.7770 |
| AGOP diagonal | 2.8620 | 5.6300 | 7.4952 |
| Mean absolute gradient | 2.6656 | 5.5886 | 7.5040 |
| Single gradient joint | 1.8269 | 1.9891 | 2.8627 |
| Single gradient top-k | 2.1070 | 4.3747 | 6.5695 |
| Recency | 7.2754 | 8.3697 | 8.9633 |
| Absolute mean gradient | 2.5406 | 5.2470 | 7.0765 |
| AGOP rank-2 per-event | 2.7249 | 5.6936 | 7.5717 |
| Integrated Gradients (64) | 4.9718 | 6.6481 | 7.1073 |
| Attention sum | 2.7210 | 4.7529 | 6.8615 |
| Random (32 average) | 0.3586 | 0.7893 | 1.8606 |

### Wikipedia / TGN*

| Method | Delete 10% | Delete 25% | Delete 50% |
|---|---:|---:|---:|
| Full AGOP joint | 1.2039 | 1.5015 | 1.6826 |
| AGOP diagonal | 1.0652 | 1.6245 | 2.2953 |
| Mean absolute gradient | 1.1285 | 1.6593 | 2.2676 |
| Single gradient joint | 1.3493 | 1.3823 | 1.5611 |
| Single gradient top-k | 1.0995 | 1.4659 | 2.2903 |
| Recency | 1.8286 | 3.0437 | 3.3207 |
| Absolute mean gradient | 1.0448 | 1.5178 | 2.4061 |
| AGOP rank-2 per-event | 1.0759 | 1.5571 | 2.3315 |
| Integrated Gradients (64) | 1.3341 | 1.4876 | 2.6084 |
| Attention sum | 0.5935 | 1.2528 | 1.2195 |
| Random (32 average) | 0.3084 | 0.5410 | 0.8791 |

### Reddit / TGN*

| Method | Delete 10% | Delete 25% | Delete 50% |
|---|---:|---:|---:|
| Full AGOP joint | 4.9258 | 4.9807 | 4.9439 |
| AGOP diagonal | 4.9474 | 5.6573 | 5.7054 |
| Mean absolute gradient | 5.0152 | 5.3472 | 5.6347 |
| Single gradient joint | 4.8261 | 4.9215 | 4.9828 |
| Single gradient top-k | 5.3904 | 5.8211 | 5.9729 |
| Recency | 6.8491 | 7.3865 | 7.1581 |
| Absolute mean gradient | 5.2358 | 5.7628 | 5.8957 |
| AGOP rank-2 per-event | 5.0376 | 5.5754 | 5.7753 |
| Integrated Gradients (64) | 4.1316 | 5.5424 | 5.6152 |
| Attention sum | 0.8066 | 3.4427 | 5.5956 |
| Random (32 average) | 0.4370 | 0.9649 | 1.9176 |

## Set-score diagnostic

At each query and budget, score the same unique union of the eleven selectors' proposals (including all random32 sets) and correlate each prediction with actual absolute native removal. Full AGOP predicts sqrt(mean_k(sum_i g_ki)^2); the diagonal control predicts sqrt(sum_i mean_k g_ki^2). The mean-absolute control predicts sum_i mean_k |g_ki|, and the single-gradient control predicts |sum_i g_i|. Average within-query Spearman across context seeds, then queries.

This pool is conditioned on the methods being compared. Easy random proposals may inflate correlations. A strong pool correlation does not imply the best extreme selected set, cross-cohort generalization, or nonlinear interactions. No undefined query is silently omitted.

| Setting | Budget | Full AGOP | Diagonal | Mean absolute | Single-gradient joint |
|---|---:|---:|---:|---:|---:|
| Wikipedia / TGAT | 10% | 0.6942 | 0.6888 | 0.6831 | 0.6156 |
| Wikipedia / TGAT | 25% | 0.4831 | 0.5844 | 0.5820 | 0.3846 |
| Wikipedia / TGAT | 50% | 0.1508 | 0.4570 | 0.4445 | 0.0755 |
| Reddit / TGAT | 10% | 0.4023 | 0.5394 | 0.5364 | 0.3556 |
| Reddit / TGAT | 25% | 0.2451 | 0.6122 | 0.6009 | 0.2286 |
| Reddit / TGAT | 50% | 0.1646 | 0.6406 | 0.6189 | 0.1848 |
| Wikipedia / TGN* | 10% | 0.5569 | 0.5598 | 0.5664 | 0.5729 |
| Wikipedia / TGN* | 25% | 0.4418 | 0.4544 | 0.4735 | 0.4685 |
| Wikipedia / TGN* | 50% | 0.2745 | 0.4339 | 0.4562 | 0.3522 |
| Reddit / TGN* | 10% | 0.5479 | 0.6741 | 0.6739 | 0.5235 |
| Reddit / TGN* | 25% | 0.5470 | 0.7121 | 0.7263 | 0.5472 |
| Reddit / TGN* | 50% | 0.4631 | 0.6611 | 0.6509 | 0.4549 |

## Optimizer and verification

Top-diagonal is one of the four starts, and every retained swap improves the full objective. Thus the selected full objective is at least the diagonal-start full objective, checked using the independent mean-squared-gradient-sum formula. This guarantee applies to the surrogate objective, not the observed structural removal effect.

| Setting | Final sets locally optimal | Nonlocal starts at cap | 25% overlap with diagonal | New native calls | Independently replayed histories | Maximum logit error |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia / TGAT | 180/180 | 12/720 | 57.0% | 150 | 2424 | 0 |
| Reddit / TGAT | 180/180 | 62/720 | 62.3% | 222 | 2775 | 0 |
| Wikipedia / TGN* | 180/180 | 2/720 | 54.3% | 204 | 2574 | 0 |
| Reddit / TGN* | 180/180 | 83/720 | 56.7% | 205 | 2728 | 0 |

Local optimality means no single improving swap above the fixed numeric threshold; it does not certify a global optimum. The cap was not increased after observing results.

Four controlled tests passed. All 12480 selection records passed regeneration/cardinality/arithmetic checks. All 2160 inherited query-by-method-by-budget means exactly match the earlier table within 1e-12. Independently loaded native models replayed all unique selected histories, including reused controls, with memory/finder restoration checked. There were 781 new native forwards and 10501 replay forwards, zero new backward passes, and no training.

## Interpretation boundaries

Full-matrix information can help a joint response surrogate without guaranteeing larger native deletion effects. Off-diagonal AGOP entries measure gradient alignment; even a linear additive predictor may have dense AGOP. The gradients describe small continuous changes to message amplitudes around 1, while removing events changes sampling and attention structure. The empirical matrix uses 16 contexts, one checkpoint per setting and already studied queries. Neither a positive nor negative result establishes the behavior of every full-AGOP estimator or selector.

The retained nine controls are the local diagnostic controls previously audited. IG64 retains its documented quadrature/discontinuity limitations. This is not a complete official-explainer or SOTA benchmark.

Machine-readable details: RESULTS.json, full_table.csv, each setting's selections/evaluation/audit/signal_diagnostic files. Protocol, source hashes, commands and comparison boundaries are in PROTOCOL.md, plan.json, README.md and COMPARABILITY_REPORT.md.
