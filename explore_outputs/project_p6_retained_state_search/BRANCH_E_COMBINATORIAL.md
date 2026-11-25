# E · Distinct starting masks and small exact games

Portfolio search spends part of the same budget on an additional constructive start. Beam search retains an alternate parent when generating a batch. Neither displaced the strongest reference-specific initializer. The signed double exchange offers a separate way to move between sets without maintaining a beam.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | A_signed | 0.16843 | 0.095772 | 0.19828 | 0.45772 | 1.0491 | 0.021412 | 0.1904 | 19 | 1 | 1 | 0.05889 | 0.18021 |
| reddit | D_double | 0.16843 | 0.083614 | 0.16938 | 0.45688 | 1.0745 | 0.028403 | 0.18138 | 19 | 1 | 1 | 0.058078 | 0.1794 |
| reddit | E_beam | 0.15231 | 0.098879 | 0.22158 | 0.48565 | 1.091 | 0.0030554 | 0.18514 | 19 | 1 | 1 | 0.068714 | 0.19004 |
| reddit | E_portfolio | 0.15231 | 0.098365 | 0.21149 | 0.47981 | 1.081 | 0.0049897 | 0.1893 | 19 | 1 | 1 | 0.066121 | 0.18744 |
| wiki | A_signed | 0.079384 | 0.048368 | 0.096321 | 0.22373 | 0.47707 | 0.10213 | 0.20351 | 19 | 1 | 1 | 0.16415 | 1.5972 |
| wiki | D_double | 0.079384 | 0.042171 | 0.075861 | 0.2162 | 0.45024 | 0.10491 | 0.21455 | 19 | 1 | 1 | 0.17152 | 1.6046 |
| wiki | E_beam | 0.074038 | 0.047803 | 0.09336 | 0.22843 | 0.48157 | 0.093796 | 0.20307 | 19 | 1 | 1 | 0.16939 | 1.6024 |
| wiki | E_portfolio | 0.074038 | 0.054879 | 0.094404 | 0.23833 | 0.51675 | 0.087876 | 0.19506 | 19 | 1 | 1 | 0.16946 | 1.6025 |

| dataset | method | regret | improving_neighbors | worlds | opt_worlds |
|---|---|---|---|---|---|
| reddit | A_empty_mean | 0 | 0 | 18 | 147 |
| reddit | A_empty_panel | 0 | 0 | 18 | 147 |
| reddit | B_secant | 0 | 0 | 17.125 | 147 |
| reddit | D_double | 0 | 0 | 17.125 | 147 |
| reddit | D_trust | 0 | 0 | 16.375 | 147 |
| reddit | E_beam | 0 | 0 | 17.125 | 147 |
| reddit | E_portfolio | 0 | 0 | 17.125 | 147 |
| reddit | P2 | 7.0135e-06 | 0.125 | 14.5 | 147 |
| reddit | P4 | 0 | 0 | 17.5 | 147 |
| reddit | ordinary | 0 | 0 | 17.125 | 147 |
| wiki | A_empty_mean | 0 | 0 | 18 | 147 |
| wiki | A_empty_panel | 5.8031e-05 | 0.125 | 18 | 147 |
| wiki | B_secant | 0 | 0 | 17.5 | 147 |
| wiki | D_double | 0 | 0 | 17.5 | 147 |
| wiki | D_trust | 0.00068049 | 0.125 | 17.5 | 147 |
| wiki | E_beam | 0 | 0 | 18.25 | 147 |
| wiki | E_portfolio | 0 | 0 | 18.25 | 147 |
| wiki | P2 | 4.1961e-07 | 0.125 | 18.25 | 147 |
| wiki | P4 | 0 | 0 | 17.5 | 147 |
| wiki | ordinary | 0 | 0 | 17.5 | 147 |

Eight-coordinate games used exact fixed-cardinality native enumeration at k=2 and 4. The final method attained the optimum on all tested games; several cheap alternatives often did too. Some effects were very small. Full-size global regret remains unknown. [Exact final results](tables/exact_final.csv) · [Figure 9](figures/09.png)

Full development results include widths 288, 576 and 1,152. This table pools the two large widths and k=8/32 on four development links per dataset. [Raw cases](tables/dev.csv)
