# Error of the same exchange forecast at different histories

P4 uses a factual derivative and optimizes a linearized omitted-feature risk over the fitting bank. The omitted complement grows at fixed k. The generator therefore scores candidate sets around a history increasingly distant from the retained history. P4 also uses a wider fitting objective than the three-reference native evaluation. The comparison supports both reference-specific local linearization and native anchoring; it does not identify one exclusive cause.

| dataset | method | mae | bias | sign | rank | top1 | top_gain | best_observed | current_grad_s |
|---|---|---|---|---|---|---|---|---|---|
| reddit | current | 0.0073279 | 0.0038611 | 0.98177 | 0.90203 | 0.875 | 0.070546 | 0.20172 | 0.015964 |
| reddit | factual_static | 0.025489 | 0.0068639 | 0.92448 | 0.73635 | 0.625 | 0.056752 | 0.20172 | 0.015964 |
| reddit | residual | 0.025489 | 0.0068639 | 0.92448 | 0.75953 | 0.5 | 0.051223 | 0.20172 | 0.015964 |
| reddit | ridge | 0.016755 | 0.0031478 | 0.89714 | 0.87651 | 0.625 | 0.067576 | 0.20172 | 0.015964 |
| reddit | secant | 0.018328 | 0.0036588 | 0.90885 | 0.76741 | 0.5 | 0.059714 | 0.20172 | 0.015964 |
| wiki | current | 0.0039605 | 0.0032424 | 0.98307 | 0.97415 | 0.625 | 0.03714 | 0.078549 | 0.050509 |
| wiki | factual_static | 0.012178 | 0.0063695 | 0.98047 | 0.85376 | 0.125 | 0.029574 | 0.078549 | 0.050509 |
| wiki | residual | 0.012178 | 0.0063695 | 0.98047 | 0.94747 | 0.125 | 0.030841 | 0.078549 | 0.050509 |
| wiki | ridge | 0.0073315 | 0.001209 | 0.92448 | 0.95829 | 0.25 | 0.031161 | 0.078549 | 0.050509 |
| wiki | secant | 0.0058565 | 0.0017701 | 0.98047 | 0.92429 | 0.125 | 0.031117 | 0.078549 | 0.050509 |

Each query, width and k has 48 candidate swaps, including high-ranked factual proposals and structurally eligible random alternatives. One in three positions fit shrinkage secants and ridge corrections. The other 32 assess reference-wise logit MAE, signed bias, sign agreement, rank correlation, exact best-proposal recovery and realized improvement. The incumbent intercept affects loss ranking but cancels from a prediction of a logit difference. All methods were scored on the same held-out swaps.

| dataset | path_bin | method | mae | rank | events | displacement | peak_affected |
|---|---|---|---|---|---|---|---|
| reddit | TGAT attention | current | 0.004362 | 0.94841 | 6.75 | 18.601 | 0 |
| reddit | TGAT attention | residual | 0.012375 | 0.88067 | 6.75 | 18.601 | 0 |
| wiki | TGN max depth <15 | current | 0.0056189 | 0.9487 | 5.1429 | 14.368 | 8.7143 |
| wiki | TGN max depth <15 | residual | 0.018323 | 0.84623 | 5.1429 | 14.368 | 8.7143 |
| wiki | TGN max depth ≥15 | current | 0.00098646 | 0.97939 | 8 | 13.077 | 29.556 |
| wiki | TGN max depth ≥15 | residual | 0.0016514 | 0.96859 | 8 | 13.077 | 29.556 |

Width, event count, active states and displacement change together. This stratification cannot isolate a causal depth effect. Reddit has a two-hop attention tree. The small held-out neighborhoods give a best observed improvement, without certifying global optimality. [Raw swap pairs, forecasts and split indices](tables/diagnosis.csv) · [Structural covariates](tables/structure.csv)

[Figure 3](figures/03.png) · [Figure 6](figures/06.png)
