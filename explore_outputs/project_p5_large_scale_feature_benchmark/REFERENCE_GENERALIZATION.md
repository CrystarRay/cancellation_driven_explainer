# Strict unseen-reference fidelity

We held the same earlier donor values fixed across nested widths. The fitting distribution is the fitting mean and 24 empirical rows, each broadcast onto eligible coordinates of the original events. Eight evaluation donors differ in projected value from every P5 fitting row and mean, prior P4 fitting/development bank values and earlier P5 development evaluation rows. We checked uniqueness directly on the eligible coordinates at every confirmed width. Model selection never received a held-out result.

| dataset | ref_checks | min_projected_distance | min_withheld_vectors |
|---|---|---|---|
| reddit | 120 | 0.025527 | 8 |
| wiki | 120 | 0.0031006 | 8 |

| dataset | method | metric | n | matched_cases | p4 | other | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | unseen | 24 | 192 | 0.67194 | 0.64487 | 0.027066 | 0.010985 | 0.046984 | 0.0080834 | 0.050166 | 0.16667 |
| reddit | P2 | tail | 24 | 192 | 1.4393 | 1.3943 | 0.045002 | 0.018436 | 0.072396 | 0.014183 | 0.073728 | 0.29167 |
| reddit | matched | unseen | 24 | 192 | 0.67194 | 0.66207 | 0.0098693 | -0.0024161 | 0.024273 | -0.0026974 | 0.02633 | 0.45833 |
| reddit | matched | tail | 24 | 192 | 1.4393 | 1.4319 | 0.0073987 | -0.012622 | 0.029149 | -0.017564 | 0.033043 | 0.5 |
| reddit | wrap_ig | unseen | 24 | 192 | 0.67194 | 0.63765 | 0.034287 | 0.017231 | 0.054764 | 0.015305 | 0.057153 | 0.16667 |
| reddit | wrap_ig | tail | 24 | 192 | 1.4393 | 1.389 | 0.050359 | 0.025337 | 0.076147 | 0.025186 | 0.077678 | 0.20833 |
| wiki | P2 | unseen | 24 | 576 | 0.2416 | 0.2461 | -0.0044993 | -0.010916 | 0.0030342 | -0.0093364 | 0.0016984 | 0.66667 |
| wiki | P2 | tail | 24 | 576 | 0.61409 | 0.61821 | -0.0041203 | -0.024118 | 0.020737 | -0.021178 | 0.014617 | 0.70833 |
| wiki | matched | unseen | 24 | 576 | 0.2416 | 0.24427 | -0.002664 | -0.012625 | 0.011001 | -0.010116 | 0.0089058 | 0.66667 |
| wiki | matched | tail | 24 | 576 | 0.61409 | 0.61144 | 0.0026484 | -0.029243 | 0.048679 | -0.025643 | 0.042628 | 0.625 |
| wiki | wrap_ig | unseen | 24 | 576 | 0.2416 | 0.24714 | -0.0055421 | -0.012278 | 0.0014923 | -0.01085 | 0.00023513 | 0.66667 |
| wiki | wrap_ig | tail | 24 | 576 | 0.61409 | 0.61917 | -0.0050739 | -0.025942 | 0.01984 | -0.02279 | 0.014137 | 0.66667 |

Relative to P2, Wikipedia P4 had lower average unseen error in the registered large regime, but the confidence interval permitted deterioration beyond the registered 0.002 allowance. Reddit P4 had higher unseen error. The two datasets differ in both architecture and inputs. Evidence does not distinguish those causes. [Reference values and hashes](REFERENCE_MANIFEST.json) · [Per-query failures](tables/by_query.csv) · [Strict cross-cohort audit](tables/strict_audit.csv)

[Figure 6](figures/06_unseen.png) · [Figure 15](figures/15_robustness.png)
