# Native world counts, resource budgets and latency

A forward world is one native counterfactual history, including histories evaluated in a backward batch. Physical batches, differentiated rows and backward calls are stored separately. Frozen P4 uses one backward and ≤19 selection worlds. Full-size independent verification adds 22 worlds per distinct mask. Shared attribution vectors can be reused across k and initializers. Matched standalone charges include acquisition for every method. Exact forward/backward greedy selection costs exclude a post-selection signed gradient; producing that extra credit vector standalone adds one differentiated world and one backward.

| dataset | method | worlds | backwards | verification | select_s | warm_s | setup | total_s | rss_kib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P | 22 | 1 | 22 | 0.0291485 | 0.043793 | 0.0194986 | 0.0632916 | 2.58367e+06 |
| reddit | P2 | 24.6875 | 2.35417 | 22 | 0.0395711 | 0.0542155 | 0.0194986 | 0.0737142 | 2.58367e+06 |
| reddit | P3 | 40 | 1 | 22 | 0.0471643 | 0.0618087 | 0.0194986 | 0.0813073 | 2.58367e+06 |
| reddit | P4 | 18.9375 | 1 | 22 | 0.0267128 | 0.0413573 | 0.0194986 | 0.0608559 | 2.58367e+06 |
| reddit | gradient | 1 | 1 | 22 | 0.00594301 | 0.0205875 | 0.0194986 | 0.0400861 | 2.58367e+06 |
| reddit | matched | 18.875 | 1 | 22 | 0.025626 | 0.0402705 | 0.0194986 | 0.0597691 | 2.58367e+06 |
| reddit | owen_panel | 2653.6 | 0 | 22 | 2.02481 | 2.03945 | 0.0194986 | 2.05895 | 2.58367e+06 |
| reddit | wrap_owen | 1181.94 | 1 | 22 | 0.890651 | 0.905295 | 0.0194986 | 0.924794 | 2.58367e+06 |
| wiki | P | 22 | 1 | 22 | 0.111985 | 0.175793 | 0.110365 | 0.286158 | 2.53761e+06 |
| wiki | P2 | 23.4792 | 2.39583 | 22 | 0.146771 | 0.210579 | 0.110365 | 0.320943 | 2.53761e+06 |
| wiki | P3 | 40 | 1 | 22 | 0.188796 | 0.252604 | 0.110365 | 0.362969 | 2.53761e+06 |
| wiki | P4 | 18.9375 | 1 | 22 | 0.101252 | 0.16506 | 0.110365 | 0.275425 | 2.53761e+06 |
| wiki | gradient | 1 | 1 | 22 | 0.0245813 | 0.088389 | 0.110365 | 0.198754 | 2.53761e+06 |
| wiki | matched | 18.9167 | 1 | 22 | 0.097271 | 0.161079 | 0.110365 | 0.271443 | 2.53761e+06 |
| wiki | owen_panel | 1844.31 | 0 | 22 | 5.90603 | 5.96984 | 0.110365 | 6.0802 | 2.53761e+06 |
| wiki | wrap_owen | 1181.83 | 1 | 22 | 3.80642 | 3.87023 | 0.110365 | 3.9806 | 2.53761e+06 |

The factual logit and context construction are setup inputs to the selection counters. A fresh Reddit context also runs a factual TGAT forward, and Wikipedia may retrieve a cached factual scene. Setup latency is charged separately from the 19-world selection bound. Process-wide initialization prior to timing a pooled context is captured by the standalone workload measurements. The pooled experiment shares process caches, native prefix setup and batch verification. RSS is a worker high-water mark including model, caches and prior algorithms. The independent single-process API measurements below explicitly include setup, run four different links in order, then repeat them with the same process. Cold workload includes the first model load. These figures are distinct from the pooled solver latencies.

| dataset | run | four_query_seconds | max_process_rss_kib | mean_setup_s | mean_select_s | mean_verify_s |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | cold | 2.80224 | 2229880 | 0.626066 | 0.0551599 | 0.0181604 |
| reddit | repeat | 0.406934 | 2229880 | 0.054416 | 0.0281648 | 0.018249 |
| wiki | cold | 5.43104 | 1472400 | 0.755563 | 0.320032 | 0.277944 |
| wiki | repeat | 1.49932 | 1472400 | 0.0226153 | 0.183721 | 0.166791 |

World counts shared across offline benchmark jobs can be audited from the raw metrics, attribution caches and native mask arrays. The primary runner recorded 1594855 standalone selection-world charges across development, pruning, confirmation and wider runs, counting reuse repeatedly. The actual confirmation mask verification across all tested widths used 41954 worlds before wider-game verification. The empirical six-world scalar/batch times appear in the numerical table. [Detailed costs](tables/actual_verification.csv) · [Serial and batched qualification](tables/qualification.json) · [Standalone timings](tables/serve_wiki.csv)

[figures/09_latency.png](figures/09_latency.png)
