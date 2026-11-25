# Track A · historical feature credit rankings

Each row ranks the magnitude of a native fitting-mean credit, or uses its declared structural ordering. The outcome is the native three-reference retained-logit error of the selected top-k. The exact-game diagnostic addresses Owen attribution accuracy separately. Lowest complete-coverage mean panel error within Track A: wiki panel_gradient (0.086527), reddit panel_ig (0.49529).

| dataset | method | panel | unseen | suppression | worlds | online_s | settings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | ablation | 0.65648 | 0.7284 | -0.02428 | 864 | 3.4669 | 128 |
| reddit | author8 | 0.68231 | 0.74906 | -0.010423 | 12787 | 124.67 | 128 |
| reddit | gradient | 0.66258 | 0.72992 | -0.052566 | 1 | 0.21898 | 128 |
| reddit | ig | 0.64833 | 0.71364 | 0.0044571 | 16 | 0.35669 | 128 |
| reddit | ig64 | 0.64885 | 0.71429 | 0.0049988 | 64 | 0.68036 | 128 |
| reddit | kernel | 0.74386 | 0.81205 | 0.0089061 | 162 | 1.0183 | 128 |
| reddit | midpoint | 0.65246 | 0.70855 | 0.003453 | 1 | 0.21538 | 128 |
| reddit | perm4 | 0.6402 | 0.71544 | 0.024254 | 3416.4 | 22.221 | 128 |
| reddit | random_top | 0.76773 | 0.82302 | 0.00416 | 0 | 0.19657 | 128 |
| reddit | recency | 0.75124 | 0.8167 | -0.010251 | 0 | 0.19797 | 128 |
| reddit | structural | 0.74648 | 0.8161 | 0.0054318 | 0 | 0.19847 | 128 |
| wiki | ablation | 0.1278 | 0.21177 | 0.072255 | 864 | 22.595 | 384 |
| wiki | author8 | 0.12547 | 0.21662 | 0.073217 | 12650 | 515.29 | 384 |
| wiki | gradient | 0.1254 | 0.21186 | 0.06914 | 1 | 1.291 | 384 |
| wiki | ig | 0.12641 | 0.21213 | 0.072499 | 16 | 3.0041 | 384 |
| wiki | ig64 | 0.12684 | 0.21196 | 0.072695 | 64 | 4.3383 | 384 |
| wiki | kernel | 0.22859 | 0.3254 | 0.00013298 | 162 | 4.0071 | 384 |
| wiki | midpoint | 0.12612 | 0.21171 | 0.071435 | 1 | 1.648 | 384 |
| wiki | perm4 | 0.12672 | 0.21098 | 0.072239 | 3408.6 | 163.13 | 384 |
| wiki | random_top | 0.25147 | 0.34368 | 0.0011536 | 0 | 1.0128 | 384 |
| wiki | recency | 0.23412 | 0.33262 | 0.0019961 | 0 | 1.0179 | 384 |
| wiki | structural | 0.25248 | 0.34392 | 0.00097243 | 0 | 1.0159 | 384 |

[Wikipedia Table A by width and k](tables/wiki_table_A.csv) · [Reddit Table A](tables/reddit_table_A.csv) · [Seed stability](tables/seed_stability.csv) · [Width stability](tables/width_stability.csv)
