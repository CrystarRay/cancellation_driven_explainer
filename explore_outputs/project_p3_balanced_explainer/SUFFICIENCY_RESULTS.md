# Sparse sufficiency

P2 had the lowest mean in-panel error of the compared methods on both independent cohorts. P3 increased panel error relative to P2 by 0.02485 on Wikipedia and 0.02363 on Reddit. At the same realized native cost as hard-constrained search, P3 reduced panel error on both datasets and attained the suppression floor less often.

| dataset | method | in_mean | in_worst | out_mean | out_tail |
|---|---|---|---|---|---|
| reddit | P2 | 0.013033 | 0.023996 | 0.063796 | 0.15338 |
| reddit | P3 | 0.03666 | 0.071464 | 0.079798 | 0.17879 |
| reddit | matched_policy | 0.045436 | 0.082957 | 0.087056 | 0.19126 |
| reddit | project_p | 0.016732 | 0.023019 | 0.065292 | 0.16411 |
| wiki | P2 | 0.0029757 | 0.00583 | 0.046396 | 0.16314 |
| wiki | P3 | 0.02783 | 0.060239 | 0.055056 | 0.17789 |
| wiki | matched_policy | 0.033999 | 0.067583 | 0.055679 | 0.17586 |
| wiki | project_p | 0.003638 | 0.0053499 | 0.047053 | 0.16602 |

[Budget breakdown](tables/test_by_k.csv) · [Paired intervals](tables/paired.csv)
