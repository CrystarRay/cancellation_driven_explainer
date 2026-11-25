# Logical, physical and end-to-end computation

| dataset | selection_worlds | backwards | differentiated | verification_worlds | seconds | verify_s | total_warm | rss_kib |
|---|---|---|---|---|---|---|---|---|
| reddit | 26.8214 | 2.71429 | 6.14286 | 22 | 0.0505643 | 0.0189917 | 0.0695559 | 2.23744e+06 |
| wiki | 23.6667 | 2.37037 | 5.11111 | 22 | 0.148927 | 0.073813 | 0.22274 | 1.67135e+06 |

An unrefreshed full search uses one factual gradient world, three baseline worlds and up to six masks times three references, totaling 22. Each refresh adds three differentiated worlds in a single batched reverse call. Two refreshes give a maximum of 28. Early stopping returns the best measured incumbent. All methods are independently verified with eleven keep and eleven remove worlds. Identical selected sets across budgets and comparators were verified once physically and receive the same logical verification charge. Published-solver cache counts record actual uncached native worlds. Native gradient calls include their forward evaluation. Include verification when calculating serving latency. Method-level warm verification timing is amortized common-batch time; single-output serving latencies are measured separately.

The three archived Wikipedia prefix banks consumed 121,412,864 bytes each, with 12.49 seconds total original construction time. Earlier bank preparation was reused by every method. No new model fitting or training was run. The 160 historical rows used for query-specific reference construction, the 25-value fit bank and the associated indexing are included in setup. Fresh-process workload throughput and high-water RSS follow. RSS includes the model, library imports, raw data and allocator caches. It is not a per-method incremental allocation. Benchmark workers ran concurrently on CPU, one Torch/BLAS thread per worker, so small wall-time differences should be interpreted cautiously.

| dataset | treatment | queries | seconds | setup | select | verify | worlds | rss_kib |
|---|---|---|---|---|---|---|---|---|
| reddit | cold_start | 6 | 2.87359 | 2.35871 | 0.397775 | 0.114382 | 300 | 2243316 |
| reddit | warm_repeat | 6 | 0.447865 | 0.0801739 | 0.260924 | 0.104641 | 300 | 2243316 |
| wiki | cold_start | 6 | 3.6945 | 2.51294 | 0.766409 | 0.411812 | 291 | 1437588 |
| wiki | warm_repeat | 6 | 1.14915 | 0.0109633 | 0.731389 | 0.403255 | 291 | 1437588 |

[Native forward, derivative and four-step mask pilot](tables/pilot_cost.csv) · [Live per-query timings](tables/live_wiki.csv) · [Per-method costs](tables/test_summary.csv)
