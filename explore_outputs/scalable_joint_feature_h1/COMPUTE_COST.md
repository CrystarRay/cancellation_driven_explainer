# Exact and approximate serving costs

The held-out workload consisted of 306 requests per target/checkpoint, 3,672 in total. Each two-donor panel had 102 requests, not 65,536 coalition evaluations. Each method used identical request identities. Timing units are aggregate elapsed worker-seconds. They describe CPU serving work with parallel single-thread workers; adding them does not give parallel job wall-clock latency. Native forward rows include the rows used for gradients. [Per-method wall times and operation counts](tables/test_cost.csv)

| Panel implementation, all held-out requests | Warm seconds | Native forward rows | Reverse calls |
|---|---:|---:|---:|
| Observed gradient | 1.09 | 36 | 36 |
| Midpoint gradient | 1.02 | 36 | 36 |
| Sum of exact singletons | 1.97 | 597 | 0 |
| FEX4 AGOP | 1.92 | 180 | 36 |
| IG16 | 6.45 | 576 | 144 |
| KernelSHAP | 7.57 | 2,376 | 0 |
| Temporal Owen | 15.37 | 4,740 | 0 |
| Exact batched replay | 10.70 | 3,708 | 0 |
| Exact serial replay | 41.30 | 3,708 | 0 |

A second measurement served groups by their physical event/coordinate edits. It discarded duplicate requests, routed one-event interventions only through the corresponding donor's descendants, and reused the stored factual logit. For the singleton alternative it evaluated each of 32 unique coordinates per target/checkpoint once and reused the scores across panels. This reduced exact native rows to **3,525**, and singleton rows to **384**. Maximum discrepancies against the original computations were below 8e−14 logits. [Exact serving ledger](tables/test_cached_cost.csv) · [Singleton serving ledger](tables/test_singleton_serving.csv)

| Serving component | Exact physical group replay | Shared singleton sum |
|---|---:|---:|
| One-time full factual state-cache construction, three seeds | 12.49 s | 12.49 s |
| Target and donor graph setup, accumulated across workers | 14.49 s | 12.33 s |
| Native intervention computation after setup | 7.07 s | 0.71 s |
| Serving including setup and returning predictions | 21.56 s | 13.05 s |
| **Including shared state-cache construction** | **34.05 s** | **25.54 s** |

For unique requests in this workload, reusing singleton effects reduced intervention-kernel time about tenfold, and total accounted time by about **25%**. It introduced 5.52% normalized joint error. The exact service answered the identical request list a second time by hash lookup in **0.00174 s** after storing the results. This last number applies to an identical repeated workload only. The totals exclude provisioning software, offline structural census, request-file loading, and research-only validation. They assume the same registered queries and candidate panels are already available. Runtime and cache state can vary with worker scheduling. [Source for exact memoization](source/cached_cost.py) · [Source for shared singletons](source/singleton_serving.py)

As a separate wall-clock measurement, one fresh CPU process served all 3,672 requests sequentially using the existing on-disk state caches, including Python startup, model loading, graph construction, scoring, and parity checks. Exact serving took **15.80 s** with a 2.03 GiB peak. Shared singletons took **8.34 s** with a 2.03 GiB peak. Native state-cache creation was excluded from both timed processes. The 34.05/25.54 s totals above describe a different worker arrangement and include cache creation. This is one host-level timing run per service. [Fresh-process stopwatch results](tables/serving_wall_clock.json)

The full state cache contains 88,235 update rows across 635 commits, occupying 121,412,864 bytes per seed. Native replay itself took 2.09–2.43 s/seed; total cache construction took 3.74–4.39 s. Peak scoring-worker resident memory reached 1.93 GiB; the shared model and native data contribute to that process high-water mark. It does not measure incremental memory per method or total concurrent machine memory. The ten-query structural census took 9.00 s. H1 reused frozen FEX4 AGOP matrices. Their archived construction required 36 raw-feature fitting gradients per seed, .455–.627 s gradient extraction and .007–.010 s matrix construction after inputs were prepared. [Native cache ledger](tables/native_cache_cost.csv) · [Archived offline AGOP fit](../tgn_feature_explainer_fex4/COMPUTE_COST.md)

For the broader deep-decile cases, eight corner evaluations across four confirmation queries and three seeds used 7.19 aggregate warm seconds serial and 3.88 s batched. Full-graph replay on the extreme cases was measured separately with no donor-path pruning. These figures should not be projected onto all possible coalitions. [Broad and extreme timing](EXACT_INTERVENTION_VALIDATION.md) · [Independent replay](NUMERICAL_VALIDATION.md)

![Cold and warm explanation cost](figures/cost_and_reuse.png)
