# Integrated Gradients numerical convergence

The primary IG baseline integrates along the fitting-mean-to-factual straight line with 16 Gauss–Legendre points. One weighted derivative per interpolation point is charged. A prespecified comparison with higher quadrature on numerical qualification links motivated a supplemental full-cohort 64-node control. The acquired credit vector is stored before search. The completeness discrepancy is the absolute signed-sum error in logits.

| dataset | d | contexts | mean_error16 | max_error16 | mean_error64 | max_error64 | mean_credit_L1_change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | 576 | 16 | 0.0042428 | 0.011379 | 0.001138 | 0.0042953 | 0.028768 |
| reddit | 1152 | 16 | 0.0074398 | 0.014518 | 0.001946 | 0.0058797 | 0.0679 |
| wiki | 576 | 48 | 0.00077192 | 0.0072435 | 0.00024551 | 0.0017282 | 0.0031732 |
| wiki | 1152 | 48 | 0.0009555 | 0.0095158 | 0.00037425 | 0.0043462 | 0.0054522 |

A small completeness error constrains the sum of the credit vector. Coordinates can still have integration error or move in rank. A large error qualifies the accuracy of a given 16-node attribution; the independent replay of its selected subset remains a measured model outcome.

[Full endpoint diagnostics](tables/ig_completeness.csv) · [Supplemental protocol](locks/ig_sensitivity.md) · [Convergence figure](figures/09.pdf)
