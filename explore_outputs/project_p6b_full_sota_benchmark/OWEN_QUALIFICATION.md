# Owen solver qualification and resource recovery

The supported official-host example returned 174 attribution records in 292.6 seconds including initialization. The full-cohort common-game adapter uses the original feature function with eight event orders per valuation and up to 192 inner kernel draws per event. Monte Carlo error affects credit even when the final selected mask receives exact replay.

| dataset | method | budget | mae | max_error | efficiency |
| --- | --- | --- | --- | --- | --- |
| reddit | author | 8 | 9.0835e-07 | 2.1049e-06 | 4.9733e-06 |
| reddit | author | 32 | 5.7916e-07 | 1.5637e-06 | 1.4867e-06 |
| reddit | author | 550 | 2.7853e-07 | 6.7955e-07 | 2.7564e-07 |
| reddit | permutation | 1 | 0.00013261 | 0.00053041 | 4.7684e-07 |
| reddit | permutation | 2 | 0.00013142 | 0.00052501 | 4.7684e-07 |
| reddit | permutation | 4 | 6.3184e-05 | 0.00025298 | 4.7684e-07 |
| reddit | permutation | 8 | 3.0983e-05 | 0.00012348 | 4.7684e-07 |
| reddit | permutation | 16 | 1.2096e-05 | 4.8269e-05 | 4.7684e-07 |
| reddit | permutation | 32 | 5.8335e-06 | 2.3573e-05 | 4.7684e-07 |
| wiki | author | 8 | 2.2611e-07 | 7.4273e-07 | 3.2192e-07 |
| wiki | author | 32 | 7.0484e-08 | 2.3288e-07 | 6.8277e-08 |
| wiki | author | 550 | 2.5352e-08 | 6.8379e-08 | 2.1855e-08 |
| wiki | permutation | 1 | 7.3368e-06 | 2.7201e-05 | 4.4409e-15 |
| wiki | permutation | 2 | 7.7727e-07 | 1.6593e-06 | 4.4409e-15 |
| wiki | permutation | 4 | 2.4078e-06 | 7.2529e-06 | 4.4409e-15 |
| wiki | permutation | 8 | 1.0991e-06 | 3.1183e-06 | 4.4409e-15 |
| wiki | permutation | 16 | 3.181e-07 | 5.9541e-07 | 4.4409e-15 |
| wiki | permutation | 32 | 6.0391e-07 | 1.544e-06 | 4.4409e-15 |

MAE compares each signed raw credit with exhaustive Owen enumeration. Efficiency here is the absolute discrepancy between the sum of credits and the full-minus-empty logit, independent of wall time. The separate finite-path estimator telescopes per path. Enumerating all six event orders in the author solver is an audit-only control.

## Development width ladder

| dataset | d | outer | inner | worlds | requests | complete | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | 1152 | 8 | 192 | 18160 | 18319 | True | 209.12 |
| wiki | 1152 | 550 | 96 | 32768 | 33383 | False | 457.49 |
| reddit | 72 | 8 | 192 | 1928 | 1974 | True | 4.5203 |
| reddit | 72 | 550 | 96 | 1160 | 1212 | True | 2.8115 |
| reddit | 1152 | 8 | 192 | 18337 | 18512 | True | 72.333 |
| reddit | 1152 | 550 | 96 | 32768 | 33413 | False | 91.317 |
| wiki | 144 | 8 | 192 | 1928 | 1966 | True | 22.55 |
| wiki | 144 | 550 | 96 | 1160 | 1212 | True | 9.6914 |
| wiki | 288 | 8 | 192 | 6965 | 7100 | True | 63.962 |
| wiki | 288 | 550 | 96 | 18496 | 19392 | True | 180.49 |
| wiki | 576 | 8 | 192 | 7931 | 8065 | True | 121.24 |
| wiki | 576 | 550 | 96 | 18496 | 19392 | True | 234.25 |
| reddit | 576 | 8 | 192 | 7931 | 8065 | True | 25.681 |
| reddit | 576 | 550 | 96 | 18496 | 19392 | True | 61.35 |
| wiki | 72 | 8 | 192 | 1736 | 1773 | True | 17.942 |
| wiki | 72 | 550 | 96 | 1160 | 1212 | True | 8.1751 |
| reddit | 144 | 8 | 192 | 1928 | 1974 | True | 4.0355 |
| reddit | 144 | 550 | 96 | 1160 | 1212 | True | 2.8177 |
| reddit | 288 | 8 | 192 | 7928 | 8065 | True | 18.893 |
| reddit | 288 | 550 | 96 | 18496 | 19392 | True | 45.583 |

## Original confirmation links

| dataset | method | d | attempts | completed | total_worlds | worker_seconds | mean_worlds | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | author550 | 576 | 4 | 4 | 73984 | 637.5 | 18496 | 159.38 |
| reddit | author550 | 1152 | 4 | 0 | 131072 | 1029.3 | 32768 | 257.32 |
| reddit | author8 | 576 | 16 | 16 | 121099 | 924.4 | 7568.7 | 57.775 |
| reddit | author8 | 1152 | 16 | 16 | 288100 | 3053 | 18006 | 190.81 |
| wiki | author550 | 576 | 4 | 4 | 73984 | 1605.3 | 18496 | 401.32 |
| wiki | author550 | 1152 | 4 | 0 | 131072 | 1490.8 | 32768 | 372.7 |
| wiki | author8 | 576 | 48 | 48 | 356391 | 16369 | 7424.8 | 341.03 |
| wiki | author8 | 1152 | 48 | 48 | 857967 | 32846 | 17874 | 684.29 |

At width 576 the following methods were evaluated on the same four extension links per dataset. The matched subset is descriptive. At width 1,152 every 550/96 extension attempt exhausted the cap.

| dataset | method | links | settings | panel | unseen | worlds | selection_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | P6 | 4 | 16 | 0.028848 | 0.33796 | 18 | 2.3674 |
| wiki | author8 | 4 | 16 | 0.11812 | 0.34548 | 7304.2 | 308.33 |
| wiki | author550 | 4 | 16 | 0.23512 | 0.45255 | 18496 | 401.32 |
| wiki | wrap_author8 | 4 | 16 | 0.033259 | 0.33174 | 7326.1 | 310.17 |
| wiki | wrap_author550 | 4 | 16 | 0.047328 | 0.35979 | 18518 | 401.7 |
| reddit | P6 | 4 | 16 | 0.10423 | 0.44558 | 18 | 0.11635 |
| reddit | author8 | 4 | 16 | 0.5008 | 0.50323 | 7398.2 | 67.561 |
| reddit | author550 | 4 | 16 | 0.54059 | 0.59495 | 18496 | 159.38 |
| reddit | wrap_author8 | 4 | 16 | 0.12864 | 0.43255 | 7420.2 | 67.839 |
| reddit | wrap_author550 | 4 | 16 | 0.12472 | 0.43558 | 18518 | 159.92 |

For any incomplete 550/96 acquisition the cap is 32,768 distinct native worlds. The solver spends that budget estimating conditional values for event orders and feature coalitions, with many requested worlds shared. Original author solver: not completed at this width under the stated resource limit for the attempts marked incomplete. Only complete credit vectors enter subset comparisons. The 8/192 adapter has its own measured status at both widths.

[Exact numerical trials](tables/exact.csv) · [Group and player counts](tables/owen_dimensions.csv) · [Ranks across independent samples](tables/attribution_repeatability.csv) · [Path variability](tables/permutation_sampling_variance.csv) · [All budgets and timings](tables/attempts.csv)
