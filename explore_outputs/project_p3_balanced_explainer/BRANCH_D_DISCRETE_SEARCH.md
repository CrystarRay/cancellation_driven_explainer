# D · Discrete search

Compared single swaps, simultaneous double swaps, a two-parent beam, and a ridge correction fit to measured mask residuals. Each proposal still receives exact native verification. Beam search reduced unseen mean relative to hard single-swap search on both selection cohorts, with lower Wikipedia floor attainment. Double swaps increased attainment on their own while worsening retention.

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds |
|---|---|---|---|---|---|---|---|
| reddit | A_hard | 0.10019 | 0.12062 | 0.25333 | 0.04823 | 0.75 | 40 |
| reddit | D_beam | 0.099746 | 0.10999 | 0.21477 | 0.051866 | 0.75 | 40 |
| reddit | D_conditional | 0.097549 | 0.11666 | 0.24048 | 0.042776 | 0.6875 | 30.625 |
| reddit | D_pair | 0.11218 | 0.1309 | 0.26443 | 0.061756 | 1 | 39.25 |
| reddit | D_refresh | 0.097498 | 0.11656 | 0.24006 | 0.042285 | 0.6875 | 31 |
| reddit | D_ridge | 0.10026 | 0.1206 | 0.25294 | 0.047803 | 0.75 | 40 |
| wiki | A_hard | 0.057592 | 0.0767 | 0.17282 | 0.13167 | 0.75 | 39.25 |
| wiki | D_beam | 0.052624 | 0.070398 | 0.15923 | 0.13339 | 0.6875 | 38.875 |
| wiki | D_conditional | 0.039241 | 0.060888 | 0.16188 | 0.11694 | 0.25 | 29.875 |
| wiki | D_pair | 0.066436 | 0.08528 | 0.17673 | 0.14032 | 0.8125 | 39.25 |
| wiki | D_refresh | 0.039241 | 0.060888 | 0.16188 | 0.11694 | 0.25 | 30.25 |
| wiki | D_ridge | 0.056291 | 0.075938 | 0.17278 | 0.13197 | 0.75 | 39.25 |

At the same one-round depth, factual, conditional and refreshed gradients produced identical average attainment on each development dataset. Refresh added differentiated worlds. [Depth-matched tests](tables/supplement.csv) · [Combination experiment](COMPONENT_COMBINATION.md)
