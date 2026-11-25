# Fresh chronological confirmation

Fourteen new links per dataset, three Wikipedia seeds, one Reddit checkpoint and four budgets yield 224 matched model-query-budget cases. Selections were saved before the held-out donor rows were constructed. All cases completed. Differences below are P3 minus P2. Intervals use 10,000 paired resamples of query IDs within dataset, keeping all its budgets, references and seeds together. A second interval resamples neighboring pairs as seven clusters.

| dataset | metric | n | delta | median | lo | hi | adjacent_lo | adjacent_hi |
|---|---|---|---|---|---|---|---|---|
| reddit | in_mean | 14 | 0.023628 | 0.011339 | 0.010908 | 0.039265 | 0.010796 | 0.037474 |
| reddit | out_mean | 14 | 0.016002 | 0.0094188 | 0.0089452 | 0.024311 | 0.010128 | 0.02182 |
| reddit | suppression | 14 | 0.027542 | 0.016423 | 0.01392 | 0.043066 | 0.013946 | 0.0413 |
| reddit | attain | 14 | 0.39286 | 0.25 | 0.21429 | 0.58929 | 0.25 | 0.55357 |
| wiki | in_mean | 14 | 0.024854 | 0.0063322 | 0.0066689 | 0.051273 | 0.0054784 | 0.049068 |
| wiki | out_mean | 14 | 0.0086602 | 0.0038762 | -0.0016904 | 0.019652 | -0.002648 | 0.019421 |
| wiki | suppression | 14 | 0.026482 | 0.0067041 | 0.006924 | 0.053691 | 0.0056509 | 0.052087 |
| wiki | attain | 14 | 0.13095 | 0.083333 | 0.059524 | 0.20238 | 0.077381 | 0.17262 |

The registered balanced goal failed on both datasets. Wider scope was tested separately on two of these links per dataset. [Per-query measurements](tables/test_by_query.csv) · [Raw runs](runs/test)
