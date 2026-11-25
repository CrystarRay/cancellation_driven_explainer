# Historical depth and attribution error

Depth counts actual native GRU transitions on a path. Each query contributes a donor at one, two-to-three, and at least four required updates. Long donors reached the predictor through between four and eight updates depending on the path. Direct and mixed donors keep their own strata. The six graph queries, rather than coordinates or checkpoint repeats, are the units of resampling. [Graph audit](DEPENDENCY_DEPTH_AUDIT.md) · [All 95% paired intervals](tables/test_paired_depth.csv)

| Method | Long minus short normalized MAE | Query-cluster 95% interval |
|---|---:|---:|
| Observed gradient | +.0044 | [−.0101, +.0209] |
| Midpoint | +.0006 | [−.0295, +.0294] |
| IG | −.00001 | [−.0306, +.0273] |
| AGOP secant | −.0014 | [−.0323, +.0291] |
| Temporal Owen | −.0756 | [−.2196, +.0190] |
| KernelSHAP | −.0607 | [−.2168, +.0419] |
| Exact singleton | 0 | [0, 0] |

Observed-gradient raw singleton MAE was approximately 0.000023 logits for short, 0.000016 for medium, and 0.000012 for long. The scale of the actual long effects was smaller on average. The query-averaged observed-gradient normalized errors from short to long were .0416 → .0630, .0496 → .0383, and .0418 → .0448 for seeds 11, 29 and 47. Half of the six query-level differences were positive. Removing unchanged coordinates from the rank analysis gave mean long magnitude Spearman .9932. Pooling absolute errors and effects before division instead yielded .0511 short and .0385 long. Weighting small-effect games equally therefore matters. [Per-seed results](tables/test_by_seed.csv) · [Per-query results](tables/test_by_query.csv) · [Active-coordinate scores](tables/pooled_accuracy.csv)

All short donors terminated in neighbor memory. Comparison restricted to four queries with exclusively neighbor-memory terminals for both donors produced a +.0083 normalized-error difference [−.0090, +.0280]. Median ages were 16,591 s short and 35,036 s long, and median path counts were 2 and 36. Reference displacements, activity and target-history overlap also differ. No within-event randomized manipulation holds these factors fixed while increasing depth. [Restricted comparison](tables/matched_neighbor_only.csv) · [Confounder ledger](tables/confounding_by_depth.csv)

![Measured depth and signed accuracy](figures/02_accuracy_depth.png)
![Signed estimates compared with forward effects](figures/03_signed_effects.png)
