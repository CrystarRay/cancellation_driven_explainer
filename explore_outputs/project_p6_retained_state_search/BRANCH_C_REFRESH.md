# C · Paying for a derivative refresh

Always refresh recomputes all three current-mask derivatives before each exchange batch. Once, disagreement, drift and cost variants reuse slopes between nearby sets. Drift compares the native retained residual with the original linear prediction. The cost trigger waits for disappointing realized improvement and a material residual. Current gradients improved prediction accuracy; repeated derivatives increased cost and gave mixed unseen-reference transfer. The frozen method refreshes zero times after initialization.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | A_signed | 0.16843 | 0.095772 | 0.19828 | 0.45772 | 1.0491 | 0.021412 | 0.1904 | 19 | 1 | 1 | 0.05889 | 0.18021 |
| reddit | B_current | 0.16843 | 0.082028 | 0.17976 | 0.45284 | 1.0482 | 0.013797 | 0.171 | 22 | 2 | 4 | 0.064626 | 0.18595 |
| reddit | C_always | 0.16843 | 0.079326 | 0.18217 | 0.45058 | 1.0527 | 0.01394 | 0.17186 | 25 | 3 | 7 | 0.076598 | 0.19792 |
| reddit | C_cost | 0.16843 | 0.093353 | 0.19135 | 0.45317 | 1.0424 | 0.014243 | 0.18797 | 19.75 | 1.25 | 1.75 | 0.053826 | 0.17515 |
| reddit | C_disagree | 0.16843 | 0.087601 | 0.1905 | 0.44798 | 1.0359 | 0.022512 | 0.17381 | 21.625 | 1.875 | 3.625 | 0.062646 | 0.18397 |
| reddit | C_drift | 0.16843 | 0.081762 | 0.17813 | 0.4534 | 1.0479 | 0.016145 | 0.17328 | 21.812 | 1.9375 | 3.8125 | 0.062574 | 0.1839 |
| reddit | P2 | 0.13235 | 0.071656 | 0.15003 | 0.46427 | 1.0658 | 0.064054 | 0.1965 | 26.312 | 2.4375 | 5.3125 | 0.093642 | 0.21496 |
| wiki | A_signed | 0.079384 | 0.048368 | 0.096321 | 0.22373 | 0.47707 | 0.10213 | 0.20351 | 19 | 1 | 1 | 0.16415 | 1.5972 |
| wiki | B_current | 0.079384 | 0.037715 | 0.073895 | 0.2179 | 0.45779 | 0.089221 | 0.19341 | 22 | 2 | 4 | 0.20322 | 1.6363 |
| wiki | C_always | 0.079384 | 0.036106 | 0.069955 | 0.216 | 0.45808 | 0.087162 | 0.19164 | 25 | 3 | 7 | 0.25424 | 1.6873 |
| wiki | C_cost | 0.079384 | 0.047452 | 0.093624 | 0.2239 | 0.47723 | 0.086383 | 0.18815 | 19.938 | 1.3125 | 1.9375 | 0.19498 | 1.628 |
| wiki | C_disagree | 0.079384 | 0.03789 | 0.074412 | 0.21647 | 0.46014 | 0.089512 | 0.19435 | 22 | 2 | 4 | 0.23434 | 1.6674 |
| wiki | C_drift | 0.079384 | 0.037611 | 0.073768 | 0.21839 | 0.4587 | 0.089712 | 0.1939 | 21.062 | 1.6875 | 3.0625 | 0.18267 | 1.6157 |
| wiki | P2 | 0.068161 | 0.032864 | 0.059353 | 0.22068 | 0.46237 | 0.099398 | 0.22034 | 25.562 | 2.3125 | 4.9375 | 0.25694 | 1.69 |

[Figure 7](figures/07.png)

Full development results include widths 288, 576 and 1,152. This table pools the two large widths and k=8/32 on four development links per dataset. [Raw cases](tables/dev.csv)
