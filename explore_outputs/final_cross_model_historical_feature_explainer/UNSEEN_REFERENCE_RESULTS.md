# Generalization to eight withheld donors

The fitting-panel mean, worst fitting error, unseen mean and empirical upper-quarter tail use eleven independently verified native keep logits per mask. The tail averages the two largest of eight held-out errors. Donor IDs and displacements are stored by query. P6’s raw-game fitting advantage against gradient search did not establish an unseen win in any raw setting.

| dataset | model | panel | worst | unseen | tail |
| --- | --- | --- | --- | --- | --- |
| reddit | TGAT | 0.28537 | 0.55729 | 0.63237 | 1.317 |
| reddit | TGN | 0.041375 | 0.096921 | 0.14021 | 0.32295 |
| uci | TGAT | 0.13012 | 0.2295 | 0.22564 | 0.42727 |
| uci | TGN | 0.114 | 0.20636 | 0.19121 | 0.37151 |
| wiki | TGAT | 0.071717 | 0.13445 | 0.32652 | 0.73041 |
| wiki | TGN | 0.026657 | 0.055288 | 0.20142 | 0.54916 |

Table 4 (all methods) is `tables/table4_unseen.csv`. P2 has lower unseen error than P6 on both UCI architectures in the query and block analyses. Alternate fitting panels and repeated optimizer runs are recorded on the first two links at k=8 in `tables/donor_stability.csv`. Smaller-mask overlap at neighboring k is in `tables/budget_stability.csv`.
