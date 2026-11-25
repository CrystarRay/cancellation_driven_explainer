# Computation measured on CPU

Timing is per original held-out query after the context is available. Each method that consumes the observed gradient is charged for it, including the projection and gradient × difference controls. Forward rows include differentiated inputs; batched examples share a reverse call. SHAP initialization is outside query scoring. The scorer batches native value evaluations up to 16 inputs per tensor pass. Independent targets ran concurrently, using one BLAS thread per worker. Raw timings record that execution environment.

| Method | Median s | Mean s | Forward rows | Backward calls | Differentiated rows |
|---|---|---|---|---|---|
| AGOP secant | 0.02675 | 0.02795 | 5.00000 | 1.00000 | 1.00000 |
| AGOP projection | 0.01367 | 0.01531 | 1.00000 | 1.00000 | 1.00000 |
| Isotropic secant | 0.02701 | 0.02798 | 5.00000 | 1.00000 | 1.00000 |
| Midpoint | 0.01181 | 0.01270 | 1.00000 | 1.00000 | 1.00000 |
| IG16 | 0.09634 | 0.09534 | 16.00000 | 1.00000 | 16.00000 |
| Grad × difference | 0.01362 | 0.01523 | 1.00000 | 1.00000 | 1.00000 |
| TGNNSHAP port | 4.26524 | 4.17291 | 1652.00000 | 0.00000 | 0.00000 |
| KernelSHAP | 1.91582 | 1.86152 | 754.00000 | 0.00000 | 0.00000 |
| Ablation | 0.84386 | 0.82670 | 331.00000 | 0.00000 | 0.00000 |
| 4-order Owen | 3.31983 | 3.26717 | 1324.00000 | 0.00000 | 0.00000 |
| Gradient | 0.01361 | 0.01521 | 1.00000 | 1.00000 | 1.00000 |
| Gradient covariance | 0.01362 | 0.01522 | 1.00000 | 1.00000 | 1.00000 |
| PCA | 0.01362 | 0.01522 | 1.00000 | 1.00000 | 1.00000 |
| Reference distance | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

AGOP secant used one midpoint gradient and four whole-row corner logits. Its median 0.02675 s was about 159× faster than the temporal solver and 72× faster than flat KernelSHAP in this implementation. The one-backward midpoint took 0.01181 s. The comparison with midpoint gives the most practical test for a sparse explanation when event-total exactness is optional.

## Fitting and replay

Each checkpoint reuses 36 previously evaluated FEX1 fitting gradients. Archived fitting gradient extraction took 0.455–0.627 s per seed and matrix construction 0.007–0.010 s after obtaining contexts. Charging this work to 12 queries costs approximately 0.039–0.053 s/query in addition to scoring. For N queries the initial fit cost per use is (gradient extraction + geometry build)/N. Previous shared replay and qualification ran 9.24–9.79 s per seed; this includes work beyond AGOP. The current experiment starts from a cached end-of-development snapshot. Native replay to capture the 12 new contexts took 0.568–0.600 s per seed; model loading, replay and all new qualification together took 3.29–3.52 s per seed. Shared costs apply to every native method. Training was unnecessary.

## Evaluation and memory

Across all 36 contexts, group evaluation used 4407 forward rows including observations and equal-dose controls, and 11.19 aggregate worker-seconds. Identical locked feature groups were evaluated once per target–seed. The main selection-worker high-water RSS reached 1.16 GiB. A separate first-target check ran eight methods in isolated processes and reproduced every saved score. Their whole-process peaks ranged from 1.14 to 1.16 GiB. Native model initialization set a higher peak than subsequent cached attribution in those processes. These numbers do not resolve a marginal memory advantage between methods.

![Per-query cost and finite fidelity](figures/quality_cost.png)

[All method timings](tables/standalone_query_cost.csv) · [Group intervention cost](tables/evaluation_cost.csv) · [Isolated process memory](tables/representative_rss.csv)
