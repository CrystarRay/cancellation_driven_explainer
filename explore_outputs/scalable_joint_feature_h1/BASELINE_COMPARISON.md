# Joint-effect estimators

Each query supplies three two-donor panels, 16 eligible original event–feature addresses per panel, and 102 registered group requests. The estimator receives the group mask. An exact answer requires one simultaneous replacement forward when the factual logit is cached. The full power set would have 65,536 masks per panel. H1 requests only the masks in its workload. [Workload](locks/panels.json) · [Scoring implementation](source/measure.py)

Observed and midpoint gradients multiply the native derivative at the corresponding point by each observed-minus-reference coordinate difference. IG integrates over the simultaneous candidate path using 16 Gauss–Legendre nodes. Each method sums its signed credits within the requested group. The FEX4 AGOP secant uses its original per-seed metric and whole-event corner reconciliation with all ineligible coordinates fixed at observation. Temporal Owen uses the pinned author solver with 550 outer permutations and an inner cap of 32 masks per donor. Flat KernelSHAP has a 64-mask budget. Both coalition methods use the same signed raw-feature game, with structure and time fixed. H1 adapts the valuation and sample budgets. Each method's model visits and cached mask identities are saved. The singleton baseline evaluates every eligible coordinate alone with all others observed. [Inherited solver](../tgn_feature_explainer_fex4/source/published.py) · [Inherited AGOP](../tgn_feature_explainer_fex4/source/agop.py)

## Held-out estimation

Four new queries, three seeds and three panels yielded 3,672 requests. The primary evaluation includes the 3,273 requests whose physical feature intervention no method had queried during calibration, even in another panel at that target and checkpoint. All 399 overlapping requests remain in the results with a flag. Values below weight seeds equally within query and the four query clusters equally. Normalized MAE divides each query-seed's total absolute error by the larger of its total absolute effect and 1e−6 times its request count.

| Method | Signed-effect MAE, logits | Normalized MAE (95% query-cluster interval) | Signed Spearman |
|---|---:|---:|---:|
| Sum of exact singletons | .000084 | 5.52% [4.61, 6.19] | .996 |
| IG16 credits | .000143 | 8.54% [7.64, 9.44] | .970 |
| Temporal Owen credits | .000142 | 8.69% [7.73, 9.72] | .969 |
| KernelSHAP credits | .000142 | 8.85% [7.99, 9.71] | .934 |
| FEX4 AGOP secant | .000148 | 9.55% [8.39, 10.67] | .964 |
| Midpoint gradient × difference | .000161 | 10.75% [8.97, 13.77] | .958 |
| Observed gradient × difference | .000190 | 13.05% [10.55, 15.17] | .980 |
| Exact simultaneous replay | 0 by definition | 0 | 1 on variable games |

Seed-specific singleton normalized errors were 4.86%, 7.34%, and 4.35% for seeds 11, 29 and 47. Its paired MAE advantage over observed gradients was .000106 logits [.000014, .000199]. Even mathematically exact marginal credits on the independent six-cell games left 4.13–5.10% group estimation error. The attribution game and the requested conditional group loss have different answers under interactions. [All metrics](tables/test_summary.csv) · [Paired comparisons](tables/test_paired.csv) · [Per-query and per-seed results](tables/test_by_query.csv) · [Exact subgames](NUMERICAL_VALIDATION.md)

## Selecting a group

For each size, explainers nominated the group with the largest predicted absolute loss from the same unqueried menu. Each method received one fresh verification and zero adaptive group trials. Duplicate nominations shared a native call. On menus where the optimal measured loss exceeded 1e−6, the singleton choice realized 99.49% of the menu optimum [99.22, 99.82], IG 99.71%, the observed gradient 98.78%, and a uniform random nomination 22.19% [17.32, 27.06]. The best of four random draws, an explicitly extra-budget diagnostic, attained 62.11%. This is optimization over a sampled menu and a fixed-size group. It does not establish global feature discovery. Calibration calls for the score-generating methods differ and are charged in the cost comparison. [Locked selection outcomes](tables/test_selection.csv) · [Uncertainty](tables/test_secondary_intervals.csv)

![Held-out joint-effect accuracy](figures/signed_accuracy.png)
