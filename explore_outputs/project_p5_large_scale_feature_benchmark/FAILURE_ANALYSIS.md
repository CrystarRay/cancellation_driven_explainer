# Why the P4 search lost fidelity at large widths

The fixed feature budget covers a shrinking fraction of a larger, functionally active replacement pool. More features and larger perturbations change the intervention game. Within each game, P2 and the matched residual exchange found lower-error sets on average, demonstrating a search gap. Exact optimum and theoretical minimum error remain unknown.

| dataset | method | d | start | final | forecast_error | improved |
|---|---|---|---|---|---|---|
| reddit | P4 | 72 | 0.023382 | 0.008288 | 0.0035191 | 1 |
| reddit | P4 | 1152 | 0.62063 | 0.48237 | 0.063566 | 0.9375 |
| reddit | matched | 72 | 0.017042 | 0.0086275 | 0.0038862 | 0.9375 |
| reddit | matched | 1152 | 0.58443 | 0.43546 | 0.062267 | 0.9375 |
| wiki | P4 | 72 | 0.0088207 | 0.0036751 | 0.00091288 | 0.92014 |
| wiki | P4 | 1152 | 0.12124 | 0.070373 | 0.011232 | 0.98264 |
| wiki | matched | 72 | 0.0043323 | 0.0031534 | 0.00057728 | 0.71181 |
| wiki | matched | 1152 | 0.091257 | 0.058022 | 0.010029 | 0.95139 |

Start is the best measured initial set. Forecast_error is the mean absolute discrepancy between forecast and actual candidate residuals over later proposals. At 1,152 cells the bank start was worse than ordinary initialization on both models. Its two rounds improved the incumbent in most cases, yet the initial disadvantage survived. Rising forecast error and observed better competitors suggest limited proposal quality. This does not isolate the contribution of curvature, donor distribution, and finite search depth.

Author sampling saturated its per-acquisition cap, the deepest expensive census donors were excluded from bulk serving, and native greedy stopped as soon as the next complete selection step exceeded its ceiling. The two-path Owen estimator adds sampling variability. The source for each failed acquisition and achieved greedy cardinality is retained.

| dataset | d | method | attempts | mean_worlds | completion | greedy_depth | mean_seconds |
|---|---|---|---|---|---|---|---|
| reddit | 72 | author | 6 | 1029.3 | 1 | — | 1.0885 |
| reddit | 72 | greedy | 2 | 3517 | — | 32 | 3.2175 |
| reddit | 144 | author | 6 | 1105.3 | 1 | — | 1.1154 |
| reddit | 144 | greedy | 2 | 7519 | — | 32 | 6.8609 |
| reddit | 288 | author | 2 | 8192 | 0 | — | 8.9682 |
| reddit | 288 | greedy | 2 | 7952.5 | — | 16.5 | 8.443 |
| reddit | 576 | author | 2 | 8192 | 0 | — | 8.7469 |
| reddit | 576 | greedy | 2 | 7853 | — | 8 | 8.3316 |
| reddit | 1152 | author | 2 | 8192 | 0 | — | 12.569 |
| reddit | 1152 | greedy | 2 | 6899 | — | 3.5 | 10.845 |
| wiki | 72 | author | 6 | 714.67 | 1 | — | 2.9476 |
| wiki | 72 | greedy | 2 | 2725.5 | — | 32 | 11.423 |
| wiki | 144 | author | 6 | 898.67 | 1 | — | 3.6312 |
| wiki | 144 | greedy | 2 | 5760.5 | — | 32 | 24.783 |
| wiki | 288 | author | 2 | 8192 | 0 | — | 65.097 |
| wiki | 288 | greedy | 2 | 7965.5 | — | 20.5 | 66.119 |
| wiki | 576 | author | 2 | 8192 | 0 | — | 56.797 |
| wiki | 576 | greedy | 2 | 7918 | — | 10 | 53.81 |
| wiki | 1152 | author | 2 | 8192 | 0 | — | 76.162 |
| wiki | 1152 | greedy | 2 | 7190 | — | 4.5 | 51.485 |

[Independent largest deterioration examples](examples/wiki_loss.json) · [Reddit example](examples/reddit_loss.json) · [Forecasts and incumbents](tables/surrogate.csv)

[Figure 18](figures/18_example.png) · [Figure 19](figures/19_example.png)
