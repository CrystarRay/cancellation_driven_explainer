# Combining a stronger initial state and a wider exchange neighborhood

| dataset | method | panel | unseen | worlds | grad_rows | end_s |
|---|---|---|---|---|---|---|
| reddit | A_empty_panel | 0.1469 | 0.56472 | 18 | 3 | 0.16296 |
| reddit | D_double | 0.17562 | 0.55122 | 19 | 1 | 0.16472 |
| reddit | ordinary | 0.18873 | 0.55146 | 19 | 1 | 0.15989 |
| reddit | plus_D_double | 0.13629 | 0.55765 | 18 | 3 | 0.16224 |
| wiki | A_empty_panel | 0.15059 | 0.23645 | 18 | 3 | 0.97255 |
| wiki | D_double | 0.19328 | 0.25682 | 19 | 1 | 0.96105 |
| wiki | ordinary | 0.20511 | 0.25138 | 19 | 1 | 0.9596 |
| wiki | plus_D_double | 0.14746 | 0.23618 | 18 | 3 | 0.97048 |

The components address different errors. Reference-local slopes improve the starting set, while coordinated swaps widen the verified move. Both standalone methods improved mean panel error over ordinary on the selection cohort. Adding double proposals to A_empty_panel passed the locked combination gate on the same links. The search verifies the same number of candidates. Evaluating more inexpensive proposal scores increases CPU work.

[Figure 16](figures/16.png)
