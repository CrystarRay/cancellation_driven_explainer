# End-to-end costs and comparable model calls

Across the Wikipedia confirmation workload, selection took 48.5 ms on average for the frozen solver, with 14.9 ms for verification; the Reddit means were 30.3 and 9.3 ms. Warm greedy portfolio times were 46.3 and 26.6 ms before verification, using the same 22 worlds. The static six-probe solver took 50.6 and 33.0 ms. Thus the fidelity improvement is measured at equal logical model cost, with actual wall times reported rather than assumed identical.

One factual backward, three reference-only forwards, eighteen proposal forwards and seven independently verified worlds yield 29 world evaluations including verification, normally seven batched model calls. The factual readout during context construction is additional. Native exact greedy uses 3 sum_(i=0)^(k−1)(64−i) forward worlds. Backward elimination similarly scales with the number of remaining candidates. Seeds, methods and budgets share cached prefix states. Archived H1 prefix banks cost 121,412,864 bytes per seed and 12.49 s in total to build across three seeds. Both cheap gradients and the proposed method use them. No additional predictor training, fitted geometry or method-specific training cost was incurred.

Four live API executions, including setup, are below. The first link of each dataset includes initial loading; the second shares model/data caches. Host high-water RSS ran around 1.34 GiB for Wikipedia and 2.14 GiB for Reddit in benchmark processes. This includes the interpreter, checkpoint, raw features, imports and earlier methods in that process. It cannot identify a per-method allocation. All runs use CPU and one BLAS/Torch thread per worker, with independent seed workers concurrent.

| query | dataset | seconds | setup | worlds | error |
|---|---|---|---|---|---|
| 134655 | wikipedia | 1.99243 | 1.93564 | 29 | 4.00613e-17 |
| 156454 | wikipedia | 0.10041 | 0.0344595 | 29 | 8.47033e-17 |
| 577884 | reddit | 3.98246 | 3.96016 | 29 | 4.51028e-17 |
| 666144 | reddit | 0.0396346 | 0.0117982 | 29 | 3.44776e-17 |

Timing conventions matter. Ranking times for IG, Owen, KernelSHAP, midpoint and ablation charge the three-reference attribution bundle even when only the fitting-mean ranking is used. One factual gradient supplies every reference directly. Native forward greedy’s recorded seconds and batched calls measure the jointly produced k=1…32 curve, with logical worlds corrected for each individual budget. Shared baselines and derivative arrays across k can be reused. Do not sum duplicated per-budget preprocessing to estimate the whole study or compare these bundle times as standalone single-reference latency. Feature selection and CPU preparation outside model calls are included in method seconds. Shared setup, final verification and new end-to-end API examples are separate. [All measured costs](tables/all_results.csv) · [Equal-width scaling](tables/event_scaling.csv)
