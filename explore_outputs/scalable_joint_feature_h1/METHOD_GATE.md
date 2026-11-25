# Development decision

**Close method development and confirm the existing baselines.** The gate required four conditions together. The first three failed on the two development queries. The fourth has an exact engineering use: repeated queries share factual memory states. That observation alone cannot authorize an approximation. The decision and source hashes were saved before any confirmation rankings were computed. [Registered criteria](RESEARCH_QUESTION.md) · [Development measurements](tables/dev_gate.csv) · [Release](locks/release.json)

| Development query, seed 11 | Unqueried requests | Material nonadditivity in cross-event groups | Best cheap estimator | Normalized MAE | Exact/estimator cost including common setup |
|---|---:|---:|---|---:|---:|
| 135863 | 286 | 33/180 | Sum of measured singletons | 15.23% | 1.083× |
| 139854 | 285 | 0/177 | Sum of measured singletons | 2.35% | 1.108× |

1. **Material joint residuals.** 33/357 cross-event requests (9.24%) exceeded the absolute-and-relative materiality rule. The gate required at least 10%. Multiple edited features within a single donor can produce a residual in a group spanning two donors.
2. **Accuracy shortfall.** The best cheap estimator exceeded 10% normalized error on one of the two development targets. The criterion required both.
3. **Cost shortfall.** Neither target approached the required 3× inclusive ratio. These ratios charge identical measured panel setup to both services and one-half the seed’s factual replay to each development query. Charging full state-cache construction would move the ratios even closer to one.
4. **Reusable structure.** The donors share ancestors and states, allowing exact caching. The benchmark identified no additional recurring interaction pattern with the required accuracy and cost evidence.

The later numerical checks, broad and extreme donor measurements, and resource measurements use the same frozen estimators. No new predictor, estimator, fitted parameter or ablation study followed the gate. The 10% and 3× cutoffs are engineering criteria for this workload and were fixed before the development effects.
