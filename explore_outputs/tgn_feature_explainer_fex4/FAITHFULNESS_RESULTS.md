# Held-out intervention results

Each cell is an average logit magnitude over 12 chronologically sampled targets, three frozen checkpoints and four equal-weight feature counts. The third column measures the error when retaining the explanation within the two donor rows. For the equal-dose test each selected change has identical L2 norm within its target.

| Method | Removal ↑ | Retention error ↓ | Equal-dose removal ↑ |
|---|---|---|---|
| AGOP secant | 0.17458 | 0.16396 | 0.01614 |
| AGOP projection | 0.14417 | 0.17392 | 0.01399 |
| Isotropic secant | 0.17448 | 0.15995 | 0.01584 |
| Midpoint | 0.17741 | 0.16175 | 0.01581 |
| IG16 | 0.16959 | 0.15806 | 0.01587 |
| Grad × difference | 0.16638 | 0.16815 | 0.01601 |
| TGNNSHAP port | 0.16889 | 0.15719 | 0.01585 |
| KernelSHAP | 0.17147 | 0.15601 | 0.01585 |
| Ablation | 0.18091 | 0.15365 | 0.01750 |
| 4-order Owen | 0.16897 | 0.15699 | 0.01570 |
| Gradient | 0.08898 | 0.21177 | 0.02998 |
| Gradient covariance | 0.14475 | 0.17474 | 0.01406 |
| PCA | 0.12491 | 0.19429 | 0.01397 |
| Reference distance | 0.12232 | 0.17855 | 0.00917 |

![Measured feature removal and retention curves](figures/budget_curves.png)

## Changes with explanation size

| Method | Selected features | Removal ↑ | Retention error ↓ | Equal-dose removal ↑ |
|---|---|---|---|---|
| AGOP secant | 4 | 0.14704 | 0.20395 | 0.01864 |
| AGOP secant | 8 | 0.15971 | 0.18583 | 0.01692 |
| AGOP secant | 16 | 0.18066 | 0.15923 | 0.01495 |
| AGOP secant | 32 | 0.21092 | 0.10683 | 0.01403 |
| Midpoint | 4 | 0.14935 | 0.20297 | 0.01833 |
| Midpoint | 8 | 0.16443 | 0.17449 | 0.01635 |
| Midpoint | 16 | 0.18435 | 0.15995 | 0.01497 |
| Midpoint | 32 | 0.21150 | 0.10960 | 0.01361 |
| TGNNSHAP port | 4 | 0.13947 | 0.19775 | 0.01659 |
| TGNNSHAP port | 8 | 0.15377 | 0.16653 | 0.01590 |
| TGNNSHAP port | 16 | 0.18349 | 0.15898 | 0.01638 |
| TGNNSHAP port | 32 | 0.19883 | 0.10549 | 0.01455 |

## Checkpoint variation

| Method | Seed | Removal ↑ | Retention error ↓ | Equal-dose removal ↑ |
|---|---|---|---|---|
| AGOP secant | 11 | 0.23447 | 0.08850 | 0.01864 |
| AGOP secant | 29 | 0.17705 | 0.20134 | 0.01708 |
| AGOP secant | 47 | 0.11223 | 0.20203 | 0.01270 |
| Midpoint | 11 | 0.23380 | 0.09084 | 0.01822 |
| Midpoint | 29 | 0.18386 | 0.19734 | 0.01831 |
| Midpoint | 47 | 0.11456 | 0.19707 | 0.01091 |
| TGNNSHAP port | 11 | 0.21739 | 0.10163 | 0.01705 |
| TGNNSHAP port | 29 | 0.18122 | 0.18446 | 0.01859 |
| TGNNSHAP port | 47 | 0.10807 | 0.18548 | 0.01191 |
| Isotropic secant | 11 | 0.23253 | 0.08920 | 0.01809 |
| Isotropic secant | 29 | 0.17929 | 0.19772 | 0.01756 |
| Isotropic secant | 47 | 0.11161 | 0.19292 | 0.01187 |

Seed 11 favored AGOP over the temporal solver on both endpoints. Seed 29 favored the temporal solver on both. Seed 47 split the endpoints. Singleton ablation produced the best overall mean on both full-reference measures. The largest equal-dose removal was obtained by ranking pure local gradient magnitudes. The change in ordering shows how strongly a full-reference intervention depends on the available replacement distance.

## Stability

All six prespecified target–seed variants qualified under the ≤0.01-logit change rule. The largest change was 0.000583. Absolute-score top-k Jaccard averaged 1.000 for AGOP, IG16 and both SHAP solvers and 0.991 for midpoint. On an exact serialization exchange preserving event identity, AGOP, midpoint and IG16 reproduced the same scores. The bounded temporal and flat solvers averaged Jaccard 0.859 and 0.872 after aligning addresses; their sampled coalitions can depend on serialization. This comprises one reordered target across seeds. Raw-coordinate perturbations test numerical stability; the corpus has no semantic edit equivalence labels.

[Per-query interfaces and results](tables/heldout_interventions.csv) · [Stability observations](tables/stability.csv) · [Signed example](tables/example_explanation.csv)
