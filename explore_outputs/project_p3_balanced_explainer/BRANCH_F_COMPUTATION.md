# F · Replay allocation and batching

A reference-disagreement policy spends a probe on an uncertain exchange. Early stopping checks both measured fidelity objectives and the fitting-bank stability proxy. A separate five-query allocation test assigns extra rounds using pilot residual and suppression shortfall. It evaluates verified prefixes of the same search on held-out references. Fixed, random and priority schedules used identical aggregate worlds and backwards.

| dataset | policy | worlds | in_mean | out_mean | attain |
|---|---|---|---|---|---|
| reddit | adaptive | 28 | 0.05532 | 0.069755 | 0.6 |
| reddit | fixed | 28 | 0.047109 | 0.066369 | 0.75 |
| reddit | random | 28 | 0.05068 | 0.066877 | 0.45 |
| wiki | adaptive | 28 | 0.055697 | 0.10908 | 0.6 |
| wiki | fixed | 28 | 0.046165 | 0.10152 | 0.45 |
| wiki | random | 28 | 0.04673 | 0.10112 | 0.6 |

At 28 worlds per call the adaptive allocation worsened unseen error on both datasets. Single-query batching passed scalar parity. Four-query workloads measured reuse of the underlying native caches. Queries were served sequentially, with intervention worlds batched within query. [Serving costs](COMPUTE_COST.md)
