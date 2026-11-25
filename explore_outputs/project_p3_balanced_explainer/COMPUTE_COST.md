# Measured compute and memory

A fresh process served four registered links and then repeated the workload. Peak RSS includes the process, frozen model, data and caches. These are elapsed seconds and GiB.

| dataset | workload | queries | elapsed | setup | select | verify | worlds | peak_GiB |
|---|---|---|---|---|---|---|---|---|
| wiki | cold_workload | 4 | 3.7923 | 2.545 | 0.90746 | 0.3315 | 248 | 1.4073 |
| wiki | warm_workload | 4 | 1.148 | 0.034993 | 0.79094 | 0.3149 | 248 | 1.4073 |
| reddit | cold_workload | 4 | 2.9288 | 2.4917 | 0.31366 | 0.11682 | 248 | 2.128 |
| reddit | warm_workload | 4 | 0.45078 | 0.1641 | 0.1828 | 0.099729 | 248 | 2.128 |

| dataset | method | worlds | backwards | gradworlds | verify | seconds | warm_s | total_s |
|---|---|---|---|---|---|---|---|---|
| reddit | P2 | 26.339 | 2.625 | 5.875 | 22 | 0.057859 | 0.076721 | 0.1082 |
| reddit | P3 | 40 | 1 | 1 | 22 | 0.06871 | 0.087572 | 0.11905 |
| reddit | matched_policy | 40 | 1 | 1 | 22 | 0.065196 | 0.084058 | 0.11554 |
| reddit | project_p | 22 | 1 | 1 | 22 | 0.039993 | 0.058855 | 0.090335 |
| wiki | P2 | 22.054 | 2.1012 | 4.3036 | 22 | 0.1684 | 0.24846 | 0.37386 |
| wiki | P3 | 39.893 | 1 | 1 | 22 | 0.21416 | 0.29422 | 0.41962 |
| wiki | matched_policy | 39.893 | 1 | 1 | 22 | 0.21599 | 0.29605 | 0.42145 |
| wiki | project_p | 22 | 1 | 1 | 22 | 0.1384 | 0.21846 | 0.34386 |

Worlds include differentiated forward rows. The factual context build is charged in setup time and lies outside the selection-world cap. Shared benchmark verification batches unique masks and distributes elapsed time equally among them. Standalone timings include manifest validation. Concurrent benchmark work makes timing machine- and contention-dependent. The supplement charges 72 or 90 selection worlds for singleton and pair selection; its timing there covers CPU scoring from previously measured effects. [All method costs](tables/all_observations.csv) · [Actual shared verification executions](tables/verification_costs.csv)

[Actual benchmark stage costs after cross-budget credit reuse](tables/phase_cost.csv). These counts exclude supplementary diagnostics, early combination attempts and serving repetitions.
