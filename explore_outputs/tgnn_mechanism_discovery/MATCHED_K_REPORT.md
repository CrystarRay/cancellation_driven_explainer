# Matched-K robustness report

The outcome-blind frozen set contains 100 targets structurally admissible at
K=5,10,20. All no-op logits and traces match exactly.

| K | Median dependency excess | Bootstrap 95% interval | Cases >= 0.1 |
|---:|---:|---:|---:|
| 5 | 0.2834 | [0.2342, 0.3221] | 87/100 |
| 10 | 0.1973 | [0.1382, 0.2391] | 72/100 |
| 20 | 0.1763 | [0.1326, 0.2512] | 69/100 |

Paired median differences are -0.0562 for K10-K5, -0.0087 for K20-K10,
and -0.1008 for K20-K5. Only the comparisons to K=5 have bootstrap intervals
fully below zero. Gate transitions are heterogeneous; only 43/100 pass at all
three K values.

Interpretation: the behavior persists across all tested widths and is diluted
on average beyond K=5, but it is not monotonically weaker case by case. Because
the exact boundary candidate/displaced pair may change with K, this is not a
pure causal estimate of K alone.
