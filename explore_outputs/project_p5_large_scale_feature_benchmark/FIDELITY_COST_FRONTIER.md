# Which methods can attain a given fidelity or cost?

World ceilings include differentiated forward rows. Backward calls and time remain separate. For each measured explanation we used its realized cost. A fixed method such as P4 cannot supply an eight-world selection. Low-, medium- and high-depth ordinary gradient search, random search and charged attribution methods populate competing budgets. The envelope chooses the best measured panel error in hindsight; it is a performance bound for the tested methods, not a deployable selector.

| dataset | cap | method | cases |
|---|---|---|---|
| reddit | 8 | midpoint | 20 |
| reddit | 16 | grad_low | 37 |
| reddit | 32 | P2 | 24 |
| reddit | 64 | P2 | 17 |
| reddit | 128 | P2 | 15 |
| wiki | 8 | gradient | 24 |
| wiki | 16 | grad_low | 40 |
| wiki | 32 | P2 | 21 |
| wiki | 64 | P2 | 16 |
| wiki | 128 | P2 | 13 |

Here cases counts wins for the most frequent winner on the two-link cost panel at each ceiling. Fitting the same ceiling does not imply equal wall time. Compare P4 with the matched ordinary initializer at exactly equal actual worlds and backwards in same_cost.csv.

The development-locked logit-error targets were reddit 0.01010, wiki 0.00420. The fraction of cost-panel cases in which any tested method met the target was:

| dataset | d | attained |
|---|---|---|
| reddit | 72 | 0.875 |
| reddit | 144 | 0.5 |
| reddit | 288 | 0.625 |
| reddit | 576 | 0.25 |
| reddit | 1152 | 0 |
| wiki | 72 | 0.875 |
| wiki | 144 | 0.75 |
| wiki | 288 | 0.5 |
| wiki | 576 | 0.5 |
| wiki | 1152 | 0.25 |

A method was nondominated in a given case if no competitor weakly improved panel error, unseen mean and preparation-inclusive latency and strictly improved at least one. Below is the fraction of measured cases for each method. Solver coverage differs, as reported in the comparison table.

| dataset | method | nondominated |
|---|---|---|
| reddit | P2 | 0.525 |
| reddit | P4 | 0.4 |
| reddit | matched | 0.775 |
| reddit | perm_guided | 0.325 |
| reddit | wrap_ig | 0.225 |
| wiki | P2 | 0.425 |
| wiki | P4 | 0.675 |
| wiki | matched | 0.875 |
| wiki | perm_guided | 0.3 |
| wiki | wrap_ig | 0.125 |

[Time-to-target and winning method](tables/time_to_target.csv) · [Wall-clock envelope](tables/runtime_envelope.csv) · [World envelope](tables/world_envelope.csv) · [Per-case frontier](tables/frontier.csv)

[Figure 8](figures/08_end_s.png) · [Figure 10](figures/10_frontier.png)
