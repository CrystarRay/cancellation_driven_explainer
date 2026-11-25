# Where historical explanation takes time

End_s charges the original measured census and context construction, a separate measurement of candidate construction, amortized construction of the strict reference bank, attribution acquisition, search and independent verification. Warm_s includes acquisition, search and amortized native verification once reusable preparation is available. In the pooled benchmark, final verification batches distinct masks and allocates elapsed time equally per distinct mask. CPU wall time is sensitive to competing workers. The cold-process experiment separately times the first native model call and subsequent reuse. Loading frozen data and building a corpus-wide historical cache are distinct operations.

| dataset | method | setup_s | pool_s | candidate_s | reference_s | attr_s | reverse_s | forward_s | select_s | verify_s | end_s | peak_kib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0 | 0.02993 | 0.038962 | 0.083479 | 0.027228 | 0.19563 | 2.6793e+06 |
| reddit | P3 | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0 | 0.010101 | 0.069155 | 0.087933 | 0.027228 | 0.20008 | 2.6793e+06 |
| reddit | P4 | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0 | 0.010533 | 0.032164 | 0.080475 | 0.027228 | 0.19262 | 2.6793e+06 |
| reddit | gradient | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0.010439 | 0 | 0 | 0.010518 | 0.027228 | 0.12266 | 2.6793e+06 |
| reddit | ig | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0.064966 | 0 | 0 | 0.065027 | 0.027228 | 0.17717 | 2.6793e+06 |
| reddit | matched | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0 | 0.010142 | 0.031698 | 0.055248 | 0.027228 | 0.16739 | 2.6793e+06 |
| reddit | wrap_ig | 0.029861 | 0.018409 | 0.00059727 | 0.036052 | 0.064966 | 0.01026 | 0.039028 | 0.12904 | 0.027228 | 0.24119 | 2.6793e+06 |
| wiki | P2 | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0 | 0.30025 | 0.29267 | 0.60768 | 0.16941 | 1.3485 | 2.6148e+06 |
| wiki | P3 | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0 | 0.10338 | 0.52561 | 0.6401 | 0.16941 | 1.3809 | 2.6148e+06 |
| wiki | P4 | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0 | 0.099289 | 0.22296 | 0.35908 | 0.16941 | 1.0999 | 2.6148e+06 |
| wiki | gradient | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0.11469 | 0 | 0 | 0.11479 | 0.16941 | 0.85563 | 2.6148e+06 |
| wiki | ig | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0.72345 | 0 | 0 | 0.72352 | 0.16941 | 1.4644 | 2.6148e+06 |
| wiki | matched | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0 | 0.097545 | 0.21867 | 0.33077 | 0.16941 | 1.0716 | 2.6148e+06 |
| wiki | wrap_ig | 0.12824 | 0.4055 | 0.0016279 | 0.036052 | 0.72345 | 0.094379 | 0.26835 | 1.1014 | 0.16941 | 1.8422 | 2.6148e+06 |

Reverse_s and forward_s instrument differentiated search and native search replay. Standalone attribution acquisition is included in attr_s. Differentiation is included in select_s regardless of method. P4’s remaining selection time is ordinary CPU proposal construction and scoring. RSS is the high-water mark of the worker process, including cached models and earlier work, not per-feature memory. Caching and batching were available to every algorithm.

| dataset | method | run | prepare_s | select_s | verify_s | elapsed | worlds | back | peak_kib | process_wall_s_for_two |
|---|---|---|---|---|---|---|---|---|---|---|
| wiki | P4 | cold | 7.9737 | 0.24052 | 0.17127 | 8.3854 | 19 | 1 | 1399512 | 13.478 |
| wiki | P4 | repeat | 0.0062514 | 0.21767 | 0.13516 | 0.35908 | 19 | 1 | 1399512 | 13.478 |
| wiki | P2 | cold | 8.0791 | 0.85671 | 0.23544 | 9.1713 | 28 | 3 | 1405296 | 15.89 |
| wiki | P2 | repeat | 0.020744 | 0.85936 | 0.26452 | 1.1446 | 28 | 3 | 1411824 | 15.89 |
| wiki | matched | cold | 8.1588 | 0.176 | 0.12114 | 8.4559 | 19 | 1 | 1404464 | 13.171 |
| wiki | matched | repeat | 0.0041328 | 0.17021 | 0.11897 | 0.29332 | 19 | 1 | 1404464 | 13.171 |
| reddit | P4 | cold | 9.3171 | 0.16693 | 0.038405 | 9.5224 | 19 | 1 | 2243108 | 20.866 |
| reddit | P4 | repeat | 0.023676 | 0.072085 | 0.037151 | 0.13291 | 19 | 1 | 2243108 | 20.866 |
| reddit | P2 | cold | 11.995 | 0.11345 | 0.034639 | 12.143 | 22 | 1 | 2242432 | 18.918 |
| reddit | P2 | repeat | 0.016333 | 0.057068 | 0.033428 | 0.10683 | 22 | 1 | 2242432 | 18.918 |
| reddit | matched | cold | 2.6059 | 0.13039 | 0.041968 | 2.7782 | 19 | 1 | 2239676 | 6.9225 |
| reddit | matched | repeat | 0.019341 | 0.059943 | 0.03931 | 0.11859 | 19 | 1 | 2239676 | 6.9225 |

First-call elapsed includes model/data setup using an existing factual cache. Process_wall_s_for_two additionally includes interpreter startup and both calls. The three persistent Wikipedia committed-state arrays each contain 121412864 bytes. Their archived total creation time was 12.490 s. Measured common reference construction took 2.019 s for the entire enrollment. For shared serving, preparation can be paid once per compatible query/seed/pool rather than once per algorithm or feature budget. A warm-cache speedup is shared infrastructure. Timings do not isolate cache reuse from every source of process warm-up.

[Native cache cost](tables/shared_cost.json) · [Per-job workload and unique verification counts](tables/workload.csv) · [Per-case timers](tables/all_measurements.csv) · [Measured candidate construction](tables/construction.csv)

[Figure 8](figures/08_end_s.png) · [Figure 16](figures/16_costs.png)

## Four-query serving workload

One new process per dataset and method served four chronological links in sequence at 1,152 cells and k=8, then repeated them. This measurement uses pregenerated enrollment manifests. It includes per-query context construction, selection and 22 verification worlds. Shared offline census and reference preparation are reported above.

| dataset | method | phase | seconds_for_four | max_rss_kib | full_process_seconds_for_eight |
|---|---|---|---|---|---|
| reddit | P2 | first | 2.0442 | 2254968 | 5.5258 |
| reddit | P2 | repeat | 0.32464 | 2254968 | 5.5258 |
| reddit | P4 | first | 2.1205 | 2254172 | 5.7649 |
| reddit | P4 | repeat | 0.33422 | 2254172 | 5.7649 |
| reddit | matched | first | 2.0094 | 2254420 | 5.6777 |
| reddit | matched | repeat | 0.3256 | 2254420 | 5.6777 |
| wiki | P2 | first | 3.3274 | 1439564 | 7.8468 |
| wiki | P2 | repeat | 1.3922 | 1444996 | 7.8468 |
| wiki | P4 | first | 3.3442 | 1432780 | 8.1846 |
| wiki | P4 | repeat | 1.2449 | 1436192 | 8.1846 |
| wiki | matched | first | 3.0253 | 1433548 | 7.2526 |
| wiki | matched | repeat | 1.0768 | 1433548 | 7.2526 |
