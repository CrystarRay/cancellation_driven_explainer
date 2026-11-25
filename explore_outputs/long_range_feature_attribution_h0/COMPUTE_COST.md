# Measured explanation cost

Seconds below are median elapsed scoring times on CPU after constructing a target/event replay context. Times include each method’s model calls and solver work, in concurrent single-thread workers. Forward rows count separate input histories, including those used for gradients. A batched reverse operation covers multiple independent rows. These timings are hardware- and workload-dependent. [Per-game timings](tables/test_cost.csv) · [Per-depth operation counts](tables/test_depth_cost.csv)

| Method | Short (s) | Long (s) | One-event forward rows | Reverse operations |
|---|---:|---:|---:|---:|
| Observed gradient | .0094 | .0147 | 1 | 1 |
| Midpoint | .0080 | .0129 | 1 | 1 |
| AGOP secant | .0130 | .0222 | 3 | 1 |
| IG16 | .0397 | .0611 | 16 | 2 |
| Singleton ablation | .1376 | .2441 | 173 | 0 |
| KernelSHAP | .3246 | .6252 | 410 | 0 |
| Temporal Owen | .3590 | .6311 | 413 | 0 |

For two donors the cached temporal solver used 1,652 forward rows and a median 2.125 s, versus 345 rows and .383 s for ablation. Across all 96 games the observed-gradient method took 1.16 aggregate worker-seconds, IG 5.47, AGOP 1.81, ablation 22.20, KernelSHAP 55.76 and Owen 64.83. Aggregate worker time differs from elapsed parallel job duration.

Each checkpoint’s full chronological confirmation cache run took 4.29–4.71 s including model setup, 2.28–2.62 s in native replay and .130–.148 s in capture. Loading and constructing the query/event function inside scoring workers took median 2.17 s per game (range .006–7.64 s), including cold process setup and repeated cache reads. Fresh independent functional assessment took median .274 s per game including renewed singleton, sparse, dose, pair and derivative checks. Maximum reported scoring-worker resident high-water mark was 1.59 GiB, including model and dependencies. This is per process and cannot be assigned uniquely to a particular method or interpreted as total peak concurrent memory. [Game costs](tables/test_games.csv) · [Cache example](contexts/seed11/test_cost.json)

AGOP reused 36 earlier raw-feature gradients per checkpoint. The archived fit cost was .455–.627 s for fitting gradients, plus .007–.010 s for the matrix with contexts available, and 9.24–9.79 s for the earlier shared replay and qualification. H0 incurred no new AGOP fit. A cold cost comparison must allocate the common replay, target construction and method-specific fit as appropriate. H0 gives no measured AGOP efficiency advantage over one observed gradient. [Archived fitting costs](../tgn_feature_explainer_fex4/COMPUTE_COST.md)

![Cached runtime and native forward counts](figures/05_cost.png)
