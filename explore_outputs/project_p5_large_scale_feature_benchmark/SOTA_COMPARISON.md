# Independent sparse-selection and attribution comparison

The core cohort has 24 links per dataset. The expensive panel was fixed at the first two independent links of each dataset, with Wikipedia seed 11. The large-width author solver exhausted 8,192 worlds for its first reference from width 288 onward. Its larger-width errors remain unknown. The independent two-path estimator supplied hierarchical search at all five widths. The comparison below matches P4 only to the cases where the competitor actually finished; two-link confidence intervals have little population resolution.

| dataset | method | metric | n | matched_cases | p4 | other | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | ablation | panel | 2 | 16 | 0.42943 | 0.56009 | -0.13065 | -0.18732 | -0.073986 | — | — | 1 |
| reddit | ablation | unseen | 2 | 16 | 0.57694 | 0.60674 | -0.0298 | -0.03027 | -0.029329 | — | — | 1 |
| reddit | ablation | end_s | 2 | 16 | 0.21493 | 1.5029 | -1.288 | -1.8615 | -0.71453 | — | — | 1 |
| reddit | grad_extended | panel | 2 | 16 | 0.42943 | 0.29046 | 0.13897 | 0.089718 | 0.18823 | — | — | 0 |
| reddit | grad_extended | unseen | 2 | 16 | 0.57694 | 0.55607 | 0.020867 | 0.0147 | 0.027035 | — | — | 0 |
| reddit | grad_extended | end_s | 2 | 16 | 0.21493 | 0.34393 | -0.129 | -0.24011 | -0.0179 | — | — | 1 |
| reddit | greedy | panel | 2 | 4 | 0.39277 | 0.33838 | 0.076733 | 0.03204 | 0.12143 | — | — | 0 |
| reddit | greedy | unseen | 2 | 4 | 0.45806 | 0.43486 | 0.036389 | 0.010019 | 0.062759 | — | — | 0 |
| reddit | greedy | end_s | 2 | 4 | 0.19498 | 7.8653 | -6.2185 | -9.1221 | -3.3148 | — | — | 1 |
| reddit | kernel | panel | 2 | 16 | 0.42943 | 0.78363 | -0.35419 | -0.45432 | -0.25407 | — | — | 1 |
| reddit | kernel | unseen | 2 | 16 | 0.57694 | 0.82693 | -0.24999 | -0.28352 | -0.21646 | — | — | 1 |
| reddit | kernel | end_s | 2 | 16 | 0.21493 | 0.41423 | -0.1993 | -0.31939 | -0.079216 | — | — | 1 |
| reddit | perm | panel | 2 | 16 | 0.42943 | 0.57218 | -0.14275 | -0.18137 | -0.10413 | — | — | 1 |
| reddit | perm | unseen | 2 | 16 | 0.57694 | 0.62134 | -0.044404 | -0.052877 | -0.035931 | — | — | 1 |
| reddit | perm | end_s | 2 | 16 | 0.21493 | 2.4344 | -2.2194 | -2.93 | -1.5088 | — | — | 1 |
| reddit | perm_guided | panel | 2 | 16 | 0.42943 | 0.25867 | 0.17076 | 0.077501 | 0.26402 | — | — | 0 |
| reddit | perm_guided | unseen | 2 | 16 | 0.57694 | 0.51014 | 0.066801 | 0.028421 | 0.10518 | — | — | 0 |
| reddit | perm_guided | end_s | 2 | 16 | 0.21493 | 4.0576 | -3.8427 | -4.6209 | -3.0645 | — | — | 1 |
| reddit | wrap_ablation | panel | 2 | 16 | 0.42943 | 0.30658 | 0.12285 | 0.06671 | 0.17899 | — | — | 0 |
| reddit | wrap_ablation | unseen | 2 | 16 | 0.57694 | 0.56295 | 0.013986 | 0.0070493 | 0.020923 | — | — | 0 |
| reddit | wrap_ablation | end_s | 2 | 16 | 0.21493 | 1.5571 | -1.3422 | -1.9224 | -0.76196 | — | — | 1 |
| wiki | ablation | panel | 2 | 16 | 0.090082 | 0.18552 | -0.095437 | -0.11878 | -0.072092 | — | — | 1 |
| wiki | ablation | unseen | 2 | 16 | 0.25336 | 0.22716 | 0.026197 | 0.0018553 | 0.050538 | — | — | 0 |
| wiki | ablation | end_s | 2 | 16 | 2.1624 | 11.096 | -8.9338 | -10.428 | -7.4396 | — | — | 1 |
| wiki | grad_extended | panel | 2 | 16 | 0.090082 | 0.050144 | 0.039938 | 0.033131 | 0.046744 | — | — | 0 |
| wiki | grad_extended | unseen | 2 | 16 | 0.25336 | 0.22651 | 0.026849 | 0.012113 | 0.041585 | — | — | 0 |
| wiki | grad_extended | end_s | 2 | 16 | 2.1624 | 5.9588 | -3.7964 | -4.6587 | -2.9341 | — | — | 1 |
| wiki | greedy | panel | 2 | 6 | 0.11321 | 0.088761 | 0.024452 | 0.0068567 | 0.042047 | — | — | 0 |
| wiki | greedy | unseen | 2 | 6 | 0.27051 | 0.3082 | -0.037684 | -0.048683 | -0.026685 | — | — | 1 |
| wiki | greedy | end_s | 2 | 6 | 2.0773 | 42.277 | -40.199 | -42.573 | -37.826 | — | — | 1 |
| wiki | kernel | panel | 2 | 16 | 0.090082 | 0.2187 | -0.12862 | -0.15761 | -0.099633 | — | — | 1 |
| wiki | kernel | unseen | 2 | 16 | 0.25336 | 0.33315 | -0.079794 | -0.089046 | -0.070543 | — | — | 1 |
| wiki | kernel | end_s | 2 | 16 | 2.1624 | 6.1453 | -3.9828 | -5.0236 | -2.9421 | — | — | 1 |
| wiki | perm | panel | 2 | 16 | 0.090082 | 0.19009 | -0.1 | -0.12026 | -0.079751 | — | — | 1 |
| wiki | perm | unseen | 2 | 16 | 0.25336 | 0.21982 | 0.03354 | 0.003478 | 0.063602 | — | — | 0 |
| wiki | perm | end_s | 2 | 16 | 2.1624 | 16.7 | -14.538 | -16.413 | -12.662 | — | — | 1 |
| wiki | perm_guided | panel | 2 | 16 | 0.090082 | 0.052187 | 0.037895 | 0.03155 | 0.044239 | — | — | 0 |
| wiki | perm_guided | unseen | 2 | 16 | 0.25336 | 0.2444 | 0.0089607 | 0.0004066 | 0.017515 | — | — | 0 |
| wiki | perm_guided | end_s | 2 | 16 | 2.1624 | 22.503 | -20.341 | -23.544 | -17.137 | — | — | 1 |
| wiki | wrap_ablation | panel | 2 | 16 | 0.090082 | 0.057103 | 0.032979 | 0.025899 | 0.040059 | — | — | 0 |
| wiki | wrap_ablation | unseen | 2 | 16 | 0.25336 | 0.23135 | 0.022004 | 0.016004 | 0.028004 | — | — | 0 |
| wiki | wrap_ablation | end_s | 2 | 16 | 2.1624 | 11.363 | -9.2005 | -10.638 | -7.7629 | — | — | 1 |

For 72 and 144 coordinates the full adapted author implementation returned ranking, common-wrapper and three-reference guided selections. These comparisons have complete records.

| dataset | regime | metric | n | p4 | other | diff |
|---|---|---|---|---|---|---|
| reddit | 72 | panel | 2 | 0.0071145 | 0.008452 | -0.0013375 |
| reddit | 72 | unseen | 2 | 0.073262 | 0.072717 | 0.00054489 |
| reddit | 72 | end_s | 2 | 0.13148 | 3.4265 | -3.295 |
| wiki | 72 | panel | 2 | 0.00235 | 0.0017191 | 0.00063083 |
| wiki | 72 | unseen | 2 | 0.060243 | 0.06284 | -0.0025975 |
| wiki | 72 | end_s | 2 | 1.4525 | 13.434 | -11.981 |
| reddit | 144 | panel | 2 | 0.027292 | 0.020758 | 0.0065339 |
| reddit | 144 | unseen | 2 | 0.10978 | 0.13646 | -0.026684 |
| reddit | 144 | end_s | 2 | 0.23084 | 3.4879 | -3.257 |
| wiki | 144 | panel | 2 | 0.010899 | 0.0077067 | 0.003192 |
| wiki | 144 | unseen | 2 | 0.05598 | 0.056792 | -0.00081179 |
| wiki | 144 | end_s | 2 | 1.4841 | 15.043 | -13.558 |

A positive panel difference means P4 retained the factual logit less accurately. Disagreement with an Owen allocation or an IG attribution is not an attribution error when the target is a sparse subset. The experiment scores actual native intervention outcomes. [Per-width results and link counts](tables/scaling.csv) · [Solver capacity and stopped attempts](tables/solver_capacity.csv) · [All paired effects](tables/paired.csv)

[Figure 9](figures/09_worlds.png) · [Figure 11](figures/11_owen.png)
