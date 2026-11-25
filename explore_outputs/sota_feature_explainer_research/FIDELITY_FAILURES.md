# When credit ranking misses sufficient subsets

On four new development targets, enumerate every coalition of eight candidate cells (two historical events) and every size-four retained subset. Comparing exact Owen ranking with discrete optima avoids attributing differences to Monte Carlo error. Mean fitting-reference error by target follows.

| query | exact_keep | gradient | greedy_keep | owen |
|---|---|---|---|---|
| 126837 | 1.17457e-06 | 1.17457e-06 | 4.18811e-06 | 1.17457e-06 |
| 128838 | 1.24231e-06 | 7.51532e-06 | 3.59841e-05 | 7.51532e-06 |
| 130833 | 5.57743e-06 | 5.57743e-06 | 1.51917e-05 | 5.57743e-06 |
| 132836 | 0.000325632 | 0.000633571 | 0.000403346 | 0.000892414 |

This is a goal mismatch when the original task is to allocate marginal credits. At 64 cells the direct sufficiency competitors also exhibit a measurable discrete optimization gap. Their sign-aware variants, continuous masks and hard-mask rankings were retained for confirmation. [Development cases](tables/per_query.csv) · [Problem decision](SELECTED_RESEARCH_PROBLEM.md)
