# F · Fixed versus adaptive native work

Residual stopping uses dataset-specific development fidelity thresholds. Adjacent development links were also paired, assigning 16 and 48 nominal worlds by measured initial difficulty instead of 32 each. The same initial evaluations are part of both schedules. Every paired comparison used 62 realized worlds. Adaptive assignment improved mean Wikipedia retention but worsened Reddit retention, so the final policy fixes its budget.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | A_signed | 0.16843 | 0.095772 | 0.19828 | 0.45772 | 1.0491 | 0.021412 | 0.1904 | 19 | 1 | 1 | 0.05889 | 0.18021 |
| reddit | F_adaptive | 0.16843 | 0.096064 | 0.19895 | 0.45737 | 1.0496 | 0.021516 | 0.19035 | 18.625 | 1 | 1 | 0.064537 | 0.18586 |
| reddit | F_stop | 0.16843 | 0.096064 | 0.19895 | 0.45737 | 1.0496 | 0.021516 | 0.19035 | 18.625 | 1 | 1 | 0.065227 | 0.18655 |
| reddit | P2 | 0.13235 | 0.071656 | 0.15003 | 0.46427 | 1.0658 | 0.064054 | 0.1965 | 26.312 | 2.4375 | 5.3125 | 0.093642 | 0.21496 |
| reddit | P4 | 0.20098 | 0.12225 | 0.25774 | 0.48456 | 1.0974 | 0.033754 | 0.15927 | 19 | 1 | 1 | 0.083517 | 0.20484 |
| wiki | A_signed | 0.079384 | 0.048368 | 0.096321 | 0.22373 | 0.47707 | 0.10213 | 0.20351 | 19 | 1 | 1 | 0.16415 | 1.5972 |
| wiki | F_adaptive | 0.079384 | 0.048664 | 0.096765 | 0.22332 | 0.47694 | 0.10178 | 0.20293 | 17.125 | 1 | 1 | 0.14639 | 1.5794 |
| wiki | F_stop | 0.079384 | 0.048664 | 0.096765 | 0.22332 | 0.47694 | 0.10178 | 0.20293 | 17.125 | 1 | 1 | 0.14731 | 1.5804 |
| wiki | P2 | 0.068161 | 0.032864 | 0.059353 | 0.22068 | 0.46237 | 0.099398 | 0.22034 | 25.562 | 2.3125 | 4.9375 | 0.25694 | 1.69 |
| wiki | P4 | 0.092166 | 0.054343 | 0.10589 | 0.21681 | 0.45236 | 0.093001 | 0.19541 | 19 | 1 | 1 | 0.17973 | 1.6128 |

| dataset | method | panel | unseen | worlds | back | seconds |
|---|---|---|---|---|---|---|
| reddit | adaptive | 0.13971 | 0.66651 | 62 | 2 | 0.23617 |
| reddit | fixed | 0.13662 | 0.66199 | 62 | 2 | 0.21897 |
| wiki | adaptive | 0.043717 | 0.26172 | 62 | 2 | 0.42564 |
| wiki | fixed | 0.048781 | 0.26262 | 62 | 2 | 0.43257 |

[Full budget curves](tables/budget.csv) · [Figure 10](figures/10.png)

Full development results include widths 288, 576 and 1,152. This table pools the two large widths and k=8/32 on four development links per dataset. [Raw cases](tables/dev.csv)
