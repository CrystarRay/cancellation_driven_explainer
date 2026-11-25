# Scaling with group size, history and reuse

**Group size matters for an additive estimate.** The summed-singleton normalized errors were **1.90%, 5.45%, and 7.72%** at sizes 2, 4 and 8. This result includes all strata at a shared size. At size eight the two within-event masks are exact whole-event corners known during calibration, so the primary size-eight comparison contains only cross-event groups. Group size and group composition therefore both contribute to this trend. [Per-size metrics](tables/test_by_size.csv) · [Calibration overlap](audit/test_mask_overlap.csv)

| Confirmation panel | Required donor depths | Unseen requests | Effects above 1e−6 logits | Material departure from singleton additivity |
|---|---|---:|---:|---:|
| Direct + medium | 0 and 2 | 1,101 | 1,045 | 86 |
| Long + tail | 14–20 and 22–29 | 1,080 | 22 | 0 |
| Direct + tail | 0 and 22–29 | 1,092 | 869 | 41 |

Primary donors favored affordable replay graphs within prespecified depth strata. Together the long/tail panels supplied only about 0.0025% of total absolute group-effect mass. The apparently low error in these panels primarily reflects small effects and the denominator floor. The median screened long candidate touched about 10,446 GRU rows. The chosen long donors touched 14–28. Enrolling a deep donor and evaluating a broad recurrent graph are distinct achievements. [Confounding and full census](FULL_HISTORY_CENSUS.md) · [Complete group effects](tables/test_groups.csv)

**Deep effects can survive.** Independently sampling a donor from the deepest decile without the cost screen gave four confirmation donors with 147–4,732 affected GRU rows. Of 24 tested deep singleton changes, 12 exceeded 1e−6 logits. Two donors each required 37 updates. Their largest singleton effects were .00912 and 7.60e−9 logits. A second audit using unpruned full-history replay measured a nonzero whole-row response from e4422 even though its shortest path to q142071 required 74 updates. These tests sample different features and group sizes. They must not be pooled into a graph-wide prevalence estimate. [Broad donor tests](EXACT_INTERVENTION_VALIDATION.md) · [Full mutable replay](NUMERICAL_VALIDATION.md)

**Cost depends on both the number and width of affected updates.** On the primary long/tail pairs, affected state records overlapped by 0–22 across the six functional queries. The earliest connected donor can require replay through tens of thousands of affected state records. For the broader deepest-decile test cases, eight serial corner evaluations took .427 s median, versus .217 s batched. The registered whole-history corpus has far more possible feature groups than H1 evaluated. H1 assesses the actual overlapping request workload and supplies measured tail stress tests. [Cost and amortization](COMPUTE_COST.md) · [Shared ancestor counts](tables/paired_cone_reuse.csv)

![Group size and nonadditivity](figures/group_sizes.png)
