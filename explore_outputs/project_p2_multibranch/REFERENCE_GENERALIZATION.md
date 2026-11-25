# Value-disjoint donor validation

| dataset | in_mean | in_worst | out_mean | out_worst | tail90 | degradation_ratio |
|---|---|---|---|---|---|---|
| reddit | 0.0125932 | 0.0230747 | 0.0529078 | 0.150392 | 0.107398 | 4.2013 |
| wiki | 0.00350799 | 0.00734684 | 0.0712949 | 0.391561 | 0.204411 | 20.3236 |

Out-of-panel mean error was about 20.3× mean in-panel error on Wikipedia and 4.20× on Reddit. These are ratios of aggregated means and avoid unstable divisions by near-zero individual errors. Nearest fit-to-withheld Euclidean distances at eligible addresses were strictly positive in every query. Minimum confirmation distances were 0.03760 Wikipedia and 0.51973 Reddit. A replacement-vector ID alone would have missed the duplicate-value problem in Project P. [All reference IDs, intervention magnitudes and distances](tables/reference_distances.csv)

The Wikipedia target with highest mean unseen error was 145201: P2 had mean in-panel error 0.000594 and unseen error 0.479794. All such cases remain in the primary means. On Reddit, query 668310 had corresponding errors 0.02789 and 0.11031. Reference robustness beyond the registered distribution remains unresolved.
