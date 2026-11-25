# Sparse feature removal and retention

Rankings by absolute signed score were frozen for k = 4, 8, 16 and 32 before rerunning the frozen predictor. Comprehensiveness is the absolute logit change after replacing the selected coordinates. Sufficiency error is the absolute change after retaining the selected coordinates and replacing the remaining eligible cells. The difference between observed and reference is identical across all methods for a given game. Actual perturbation norms vary with the chosen coordinates and are recorded per mask. [All 2,688 held-out method/budget rows](tables/test_sparse.csv) · [Aggregates with clustered intervals](tables/test_depth.csv)

| k=16, long recurrent | Removal change ↑ | Retention error ↓ |
|---|---:|---:|
| Exact singleton ablation | .011105 | .003836 |
| Observed gradient | .010426 | .004391 |
| Midpoint | .010935 | .003081 |
| IG | .010913 | .003133 |
| AGOP secant | .010914 | .003132 |
| Temporal Owen | .011027 | .002926 |
| KernelSHAP | .010799 | .003091 |

The observed gradient recovered 96.5% of singleton Top-16 in the long stratum, slightly below the exact baseline, yet had a higher mean retention error than the coalition credits. The paired Owen-minus-gradient retention difference was −.001465 logits [−.004227, +.000064]. The AGOP-minus-gradient difference was −.001259 [−.004135, +.000368]. Mean AGOP results at this budget were nearly identical to IG. The sparse effects give no reliable basis for choosing a distinct long-range method. [Paired comparisons](tables/test_vs_gradinput.csv)

The two-event extension had 344 candidate coordinates in each of six games on two independent query IDs. Observed-gradient singleton error was .067 normalized, IG .192, AGOP .228 and Owen .260. At k=16, observed-gradient retention error was .188, AGOP .217 and Owen .300 logits. The direct donor dominated the joint gradient magnitude on average. These observations support computational feasibility across depths; two query IDs give little precision for generalization. [Joint cases](tables/test_by_query.csv) · [Locked rankings](locks/test_selections.json)

![Forward removal and retention by depth](figures/04_faithfulness.png)
