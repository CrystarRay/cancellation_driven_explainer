# H0 · Does historical feature attribution deteriorate with recurrent depth?

**Outcome B — Informative benchmark.** The observed feature gradient times the fitting-reference difference estimated single-coordinate removal about as accurately after four to five required GRU updates as after one. The paired change in normalized error was **+0.44 percentage points**, with a 95% query-cluster bootstrap interval of **−1.01 to +2.09 points**. The registered primary endpoint, raw signed-attribution MAE, changed by **−0.0000108 logits** [−0.0000551, +0.0000238]. The six queries support a bounded comparison. They do not establish equivalence at greater depths. [Paired estimates](tables/test_paired_depth.csv)

## What was measured

For each of six previously unused Wikipedia queries, structural enrollment supplied five historical events. Their raw attributes reached the prediction directly through attention, only through short, medium or long recurrent paths, or through both routes. We changed each of 172 original edit-feature coordinates in turn under a fixed historical identity and fitting-set reference. All three frozen Final1985 predictors saw exactly the same cases. There were 90 one-event evaluations plus six exploratory direct-event/long-event evaluations on the first two queries. All seven methods’ scores and rankings were sealed before fresh singleton, group removal and retention measurements. [Protocol](PROTOCOL.md) · [Cohort](cohort.csv) · [Checkpoint hashes](CHECKPOINT_MANIFEST.json)

### Signed-attribution error against finite singleton replacements

Each entry is the average game-level sum of absolute attribution errors divided by the sum of absolute measured effects. Lower is better. Direct and mixed pathways are separate conditions. Exact ablation measures this endpoint by definition.

| Explainer | Direct | Short | Medium | Long | Mixed |
|---|---:|---:|---:|---:|---:|
| Singleton ablation | 0 | 0 | 0 | 0 | 0 |
| Observed gradient × difference | .046 | .044 | .049 | .049 | .101 |
| Midpoint gradient × difference | .262 | .220 | .253 | .221 | .559 |
| Integrated Gradients | .239 | .216 | .248 | .216 | .589 |
| FEX4 AGOP secant | .261 | .222 | .255 | .221 | .570 |
| Temporal Owen, author solver | .280 | .329 | .389 | .253 | 3.878 |
| KernelSHAP | .280 | .329 | .394 | .268 | 3.687 |

The observed gradient recovered **96.5% of the exact Top-16 coordinates** in long cases, with **99.85% sign agreement** on materially nonzero effects. Mixed cases had the largest normalized errors. Changing only the reference from the fitting mean to zero on the first confirmation query changed nearly half of the Top-16 exact removal features on average. Raw edit coordinates and both references describe computational interventions. Their real-world meanings have not been established. [Complete accuracy and intervals](tables/test_depth.csv) · [Independent validation](NUMERICAL_VALIDATION.md)

## Research questions

1. **Does accuracy decline with depth?** No systematic decline was detected within the observed range. Long-minus-short normalized observed-gradient error had opposite signs in seeds 11 and 29. Four pairs matched on a neighbor-memory-only terminal route gave +0.83 points [−0.90, +2.80]. Event magnitude, update exposure and readout route still vary between donors. [Depth comparison](DEPTH_COMPARISON.md)
2. **Which methods estimated recent and long feature effects best?** Exact removal reproduced its target in every game. Among approximations, observed gradient × difference had the lowest mean singleton MAE in all five categories. Direct readout indicates zero recurrent depth and can involve an old event. [Accuracy by seed](tables/test_by_seed.csv)
3. **Why does the local gradient miss finite effects?** Independent native replay and differentiation support computational coverage. The same eight tested coordinates per game had higher Taylor error at larger doses. In long cases the mean normalized error was 0.0012 at 1% dose and 0.124 at full dose. The observed dose response supports finite nonlinearity. Its exact division between recurrence and readout depends on the intervention. [Failure analysis](FAILURE_ANALYSIS.md)
4. **Does IG improve long-range attribution?** Long singleton error was .216 for IG and .049 for the observed gradient. IG integrates along the simultaneous feature path and targets the total row contrast. Its development-qualified 16-point rule passed held-out sum completeness in 88/96 cases. [Attribution baselines](ATTRIBUTION_BASELINES.md)
5. **Does Temporal Owen better handle interactions?** Its feature credits agreed with exact restricted coalition games to numerical or sampling precision. On the long cases its singleton error was .253. Exact coalition credits themselves differed from observed-background singleton removals. H0 supplies no evidence of superior pair-interaction recovery from these marginal scores. [Functional measurements](FUNCTIONAL_FEATURE_EFFECTS.md)
6. **Any deep-path advantage from AGOP?** Its long singleton error was .221 versus .221 for plain midpoint and .049 for the observed gradient. Its apparent Top-16 retention advantage over the observed gradient on group interventions was uncertain. [Sparse comparisons](FAITHFULNESS_RESULTS.md)
7. **Which source of failure is supported?** Finite perturbation dose, pathway composition, the chosen reference and the attribution quantity all matter. Frozen-model chord interventions found curvature within both GRU propagation and readout. The study cannot isolate depth as their cause. [Numerical validation](NUMERICAL_VALIDATION.md)
8. **Do accurate singleton estimates yield useful sparse explanations?** They recover many of the same coordinates, but group ordering can differ. At long depth, k=16, observed-gradient retention error was .00439 logits versus .00293 for Owen. The paired interval for their difference included zero. [Group removals and retentions](tables/test_sparse.csv)
9. **How does cost scale?** Median cached observed-gradient scoring rose from 9.36 to 14.68 ms from short to long. Long ablation took 244 ms and Temporal Owen 631 ms. Cold graph construction, chronological replay and shared fitting are separate costs. [Compute cost](COMPUTE_COST.md)
10. **Does this justify a new TGNN explainer?** No. This evidence supports a full-path, query-local baseline for singleton replacement and an explicit choice of a coalition game when shared credit is the goal. It leaves very deep, weakly accessible histories unresolved. [Recommendation](RECOMMENDATION.md)

The historical census found 184,040 connected query/event combinations across the complete histories of the six test queries. Only 279 lay in the twelve-commit enrollment window. Six test queries from one graph, including weak-signal events, cannot establish accuracy on the 183,761 older connected combinations. [Dependency audit](DEPENDENCY_DEPTH_AUDIT.md) · [Reproduction and files](REPRODUCE.md)

![Full-path methods across recurrent and readout conditions](figures/02_accuracy_depth.png)
