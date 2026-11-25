# Transfer across replacements

The fitting mean uses 160 earlier rows. Each of the eight withheld donor vectors differs from all 25 fitting-bank vectors on the complete eligible address vector. Donor-ID buckets for evaluation are disjoint across stages. Individual coordinates may coincide. Sampling distinct eligible vectors changes the target distribution relative to sampling events at their natural frequency.

| dataset | method | in_mean | out_mean | out_tail | out_worst |
|---|---|---|---|---|---|
| reddit | P2 | 0.013033 | 0.063796 | 0.15338 | 0.19717 |
| reddit | P3 | 0.03666 | 0.079798 | 0.17879 | 0.22283 |
| reddit | matched_policy | 0.045436 | 0.087056 | 0.19126 | 0.23567 |
| reddit | project_p | 0.016732 | 0.065292 | 0.16411 | 0.21462 |
| wiki | P2 | 0.0029757 | 0.046396 | 0.16314 | 0.27652 |
| wiki | P3 | 0.02783 | 0.055056 | 0.17789 | 0.29187 |
| wiki | matched_policy | 0.033999 | 0.055679 | 0.17586 | 0.2836 |
| wiki | project_p | 0.003638 | 0.047053 | 0.16602 | 0.28244 |

P3 increased mean unseen error relative to P2 in both datasets. The paired increase was present for every Reddit query average. The following separately registered 96-coordinate check uses the same three events on the first two confirmation links per dataset.

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds |
|---|---|---|---|---|---|---|---|
| reddit | P2 | 0.022332 | 0.1135 | 0.22894 | 0.034449 | 0 | 20.125 |
| reddit | P3 | 0.070565 | 0.14534 | 0.26768 | 0.11656 | 0.125 | 40 |
| reddit | matched_policy | 0.097643 | 0.209 | 0.34941 | 0.13682 | 0.875 | 40 |
| wiki | P2 | 0.0032589 | 0.045706 | 0.13471 | -0.066094 | 0.16667 | 24 |
| wiki | P3 | 0.080707 | 0.09552 | 0.2594 | 0.011183 | 0.25 | 40 |
| wiki | matched_policy | 0.091782 | 0.087797 | 0.25036 | 0.026861 | 0.58333 | 40 |

[Reference IDs, distances and hashes](tables/reference_hashes.csv) · [All widened results](tables/wide_summary.csv)
