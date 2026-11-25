# Resource accounting

One P6 selection used 18 forward worlds, including three differentiated worlds in a single reverse call. The factual logit comes from context preparation. Verification has 22 logical worlds. Identical masks within a job can reuse the verifier result; each method is charged standalone verification. Attribution reuse across k is likewise charged per standalone explanation. Table 6 includes host preparation, first-use, repeated-query and memory observations. Here cold process includes imports, checkpoint load and first native explanation, with the existing filesystem caches available.

| dataset | model | seed | host_initialization | cold_host_to_first | fresh_process_s | warm_mean | amortized_four | peak_mib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | TGAT | 0 | 2.6741 | 3.0688 | 5.6916 | 0.1898 | 0.90955 | 2245.4 |
| reddit | TGN | 0 | 17.86 | 18.273 | 13.964 | 0.27217 | 4.7724 | 3070.9 |
| uci | TGAT | 7821 | 0.090199 | 0.18809 | 4.8171 | 0.035402 | 0.073573 | 614.24 |
| uci | TGN | 7821 | 0.19048 | 0.2637 | 4.5269 | 0.035212 | 0.092335 | 632.94 |
| wiki | TGAT | 0 | 0.56127 | 0.83244 | 3.9785 | 0.40386 | 0.511 | 1031.8 |
| wiki | TGN | 11 | 3.2739 | 3.5633 | 6.549 | 0.32379 | 1.1337 | 1440.7 |
| wiki | TGN | 29 | 2.3261 | 2.507 | 7.0667 | 0.34488 | 0.8854 | 1431.7 |
| wiki | TGN | 47 | 2.7766 | 3.0311 | 6.8131 | 0.31957 | 0.99746 | 1447.5 |

The four sequential service requests use the largest width and k=8. Per-setting online latency covers query preparation, selection and verification with an existing host. The main benchmark ran deterministic data workers concurrently on one CPU server. Times include contention and depend on implementation and hardware. RSS is process high-water memory including shared pages; it cannot isolate per-kernel or incremental method memory. `tables/table6_compute.csv`, `service_total.csv`, `ladder.csv` and `frontier.csv` give per-method resources, measured serving times, budget feasibility and full-coverage Pareto points. Disk-cold cache reconstruction and acquisition/training of archived weights are outside the online clocks.

## Isolated baseline processes

At the smallest registered width, k=4, 16 methods per cell each served four scheduled queries in a dedicated process. Table [baseline_serving.csv](tables/baseline_serving.csv) reports actual first-query startup, warm online and amortized times, preparation and peak RSS. These timings are separate from the main multiworker experiment; the machine and filesystem can still be shared.
