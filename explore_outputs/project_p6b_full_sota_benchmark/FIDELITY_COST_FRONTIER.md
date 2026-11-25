# Fidelity and compute frontiers

Nondominance uses three measured coordinates per dataset and track: mean fitting-panel loss, mean withheld-reference loss and total service cost. Every comparison includes the complete common cohort. Frontiers change with the choice of cost measure. Points on a frontier need not be best on its individual endpoints.

| dataset | track | method | panel | unseen | total_s | worlds | grad_rows | back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | B | IG3_exchange | 0.029965 | 0.21161 | 7.949 | 18 | 3 | 1 |
| wiki | B | P4 | 0.040759 | 0.20542 | 8.6585 | 18.961 | 1 | 1 |
| wiki | B | P6 | 0.02694 | 0.21403 | 8.8734 | 18 | 3 | 1 |
| wiki | A | gradient | 0.1254 | 0.21186 | 7.916 | 1 | 1 | 1 |
| wiki | A | midpoint | 0.12612 | 0.21171 | 8.273 | 1 | 1 | 1 |
| wiki | A | panel_ablation | 0.089264 | 0.22464 | 56.157 | 2592 | 0 | 0 |
| wiki | A | panel_gradient | 0.086527 | 0.22552 | 7.4357 | 1 | 1 | 1 |
| wiki | A | panel_ig | 0.086885 | 0.2253 | 11.799 | 48 | 48 | 12 |
| wiki | A | perm1 | 0.12632 | 0.21155 | 47.508 | 852.16 | 0 | 0 |
| wiki | A | perm4 | 0.12672 | 0.21098 | 169.75 | 3408.6 | 0 | 0 |
| wiki | B | wrap_panel_gradient | 0.031534 | 0.21677 | 7.8966 | 22.914 | 2 | 2 |
| reddit | B | P2 | 0.33532 | 0.61054 | 2.4348 | 25.305 | 4.3516 | 2.1172 |
| reddit | B | P6 | 0.26152 | 0.65054 | 2.392 | 18 | 3 | 1 |
| reddit | B | forward | 0.22071 | 0.66688 | 74.983 | 19673 | 0 | 0 |
| reddit | A | panel_gradient | 0.63082 | 0.74697 | 2.1637 | 1 | 1 | 1 |
| reddit | A | panel_ig | 0.49529 | 0.69133 | 2.4943 | 48 | 48 | 12 |
| reddit | A | panel_midpoint | 0.49581 | 0.69811 | 2.1972 | 3 | 3 | 3 |
| reddit | B | perm_guided | 0.27772 | 0.63592 | 20.721 | 2691 | 0 | 0 |
| reddit | B | wrap_gradient | 0.35388 | 0.60907 | 2.4863 | 23 | 2 | 2 |
| reddit | B | wrap_ig64 | 0.35174 | 0.60939 | 2.9189 | 86 | 65 | 17 |
| reddit | B | wrap_panel_author8 | 0.32905 | 0.62188 | 168.51 | 37645 | 1 | 1 |
| reddit | B | wrap_panel_gradient | 0.34226 | 0.6142 | 2.2797 | 23 | 2 | 2 |
| reddit | B | wrap_panel_ig | 0.30985 | 0.62289 | 2.6027 | 70 | 49 | 13 |
| reddit | B | wrap_panel_midpoint | 0.31131 | 0.62992 | 2.3077 | 25 | 4 | 4 |

[Wikipedia Table C](tables/wiki_table_C.csv) · [Reddit Table C](tables/reddit_table_C.csv) · [Online two-dimensional frontier](figures/17.pdf)
