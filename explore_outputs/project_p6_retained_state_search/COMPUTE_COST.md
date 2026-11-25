# Native work, wall time and cache reuse

| dataset | method | setup_s | build_s | selection_s | verify_s | end_s | peak_kib | worlds | back | grad_rows |
|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | 0.028655 | 0.020054 | 0.051175 | 0.025046 | 0.14034 | 2.6426e+06 | 18 | 1 | 3 |
| reddit | P2 | 0.028655 | 0.020054 | 0.068448 | 0.025046 | 0.15761 | 2.6426e+06 | 25.305 | 2.1172 | 4.3516 |
| reddit | P4 | 0.028655 | 0.020054 | 0.067619 | 0.025046 | 0.15678 | 2.6426e+06 | 18.953 | 1 | 1 |
| reddit | P6 | 0.028655 | 0.020054 | 0.056533 | 0.025046 | 0.14569 | 2.6426e+06 | 18 | 1 | 3 |
| reddit | ordinary | 0.028655 | 0.020054 | 0.048066 | 0.025046 | 0.13723 | 2.6426e+06 | 19 | 1 | 1 |
| wiki | IG3_exchange | 0.21926 | 0.44275 | 0.31199 | 0.14972 | 1.1391 | 2.5612e+06 | 18 | 1 | 3 |
| wiki | P2 | 0.21926 | 0.44275 | 0.50169 | 0.14972 | 1.3288 | 2.5612e+06 | 26.453 | 2.5052 | 5.5156 |
| wiki | P4 | 0.21926 | 0.44275 | 0.29253 | 0.14972 | 1.1197 | 2.5612e+06 | 18.961 | 1 | 1 |
| wiki | P6 | 0.21926 | 0.44275 | 0.31518 | 0.14972 | 1.1423 | 2.5612e+06 | 18 | 1 | 3 |
| wiki | ordinary | 0.21926 | 0.44275 | 0.2751 | 0.14972 | 1.1022 | 2.5612e+06 | 18.953 | 1 | 1 |

| dataset | method | phase | four_queries_s | context_s | search_s | verification_s | firsts_and_repeats_process_s | rss_kib | recurrent_parent_ids | previous_parent_ids |
|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | first | 2.486 | 2.1844 | 0.21354 | 0.088012 | 6.773 | 2585692 | 0 | 0 |
| reddit | P2 | repeat | 0.29248 | 0.053899 | 0.15309 | 0.085497 | 6.773 | 2585692 | 0 | 0 |
| reddit | P6 | first | 2.6048 | 2.3006 | 0.21282 | 0.091368 | 7.0384 | 2585692 | 0 | 0 |
| reddit | P6 | repeat | 0.29762 | 0.057001 | 0.15272 | 0.0879 | 7.0384 | 2585692 | 0 | 0 |
| reddit | ordinary | first | 2.4366 | 2.176 | 0.17706 | 0.083475 | 6.707 | 2585692 | 0 | 0 |
| reddit | ordinary | repeat | 0.25834 | 0.052391 | 0.12464 | 0.081311 | 6.707 | 2585692 | 0 | 0 |
| wiki | P2 | first | 3.9452 | 2.5768 | 0.94352 | 0.42492 | 9.3335 | 2585692 | 530 | 0 |
| wiki | P2 | repeat | 1.4231 | 0.018251 | 0.96754 | 0.43731 | 9.3335 | 2585692 | 530 | 530 |
| wiki | P6 | first | 3.8215 | 2.601 | 0.76093 | 0.45965 | 10.37 | 2585692 | 530 | 0 |
| wiki | P6 | repeat | 1.2193 | 0.01898 | 0.75006 | 0.45022 | 10.37 | 2585692 | 530 | 530 |
| wiki | ordinary | first | 10.59 | 7.558 | 2.0285 | 1.0036 | 19.156 | 2585692 | 530 | 0 |
| wiki | ordinary | repeat | 2.9766 | 0.081813 | 1.9143 | 0.98049 | 19.156 | 2585692 | 530 | 530 |

P6 uses 18 logical selection worlds, including three differentiated worlds in one backward call. Verification is charged independently at 22 worlds per explanation. Ranking, CPU candidate scoring, derivatives and selection measurements are included in selection_s. The common benchmark batches verification of distinct selected masks and divides elapsed time by the number of distinct masks. End_s includes native context, full structural census time for the link and an amortized measured reference preparation charge. It assumes the frozen corpus prefix cache and raw dataset already exist. Independent isolated runs separately include process startup, cold native loading and repeated warm use. Peak RSS is a process high-water mark, including shared models. Historical preparation can dominate short explanations.

The serving table counts distinct parent-state IDs accessed per query and those already accessed by a previous query in that process. Donor histories change across links. Repeated queries reuse complete native contexts. TGAT has no recurrent parent-state count. Each Wikipedia seed uses a prebuilt 121,412,864-byte state cache. The previous release measured cache build cost; it is common to all methods. End_s excludes rebuilding that corpus-wide asset for every individual query. The separate cold checks time serial versus batched worlds. [Shared cache build measurements](../project_p5_large_scale_feature_benchmark/tables/shared_cost.json) · [Entire enrollment timing](tables/enrollment_timing.json) · [Serial and batched checks](tables/fresh_native.csv)
