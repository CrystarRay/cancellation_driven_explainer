# Native predicted-class suppression

The factual logit orients the target before selection. Positive values weaken the factual predicted class. Absolute output movement is shown separately. Both metrics here average the three fitting-reference removal histories.

| dataset | method | suppression | absolute | settings |
| --- | --- | --- | --- | --- |
| reddit | P2 | 0.39462 | 0.52031 | 128 |
| reddit | P4 | 0.19472 | 0.37232 | 128 |
| reddit | P6 | 0.30015 | 0.44169 | 128 |
| reddit | ablation | -0.02428 | 0.27483 | 128 |
| reddit | forward | 0.30728 | 0.4115 | 128 |
| reddit | ig | 0.0044571 | 0.28963 | 128 |
| reddit | mask | 0.40121 | 0.63539 | 128 |
| reddit | ordinary | 0.20089 | 0.37485 | 128 |
| reddit | wrap_author8 | 0.39308 | 0.50822 | 128 |
| wiki | P2 | 0.038079 | 0.22239 | 384 |
| wiki | P4 | 0.045163 | 0.21394 | 384 |
| wiki | P6 | 0.039606 | 0.22251 | 384 |
| wiki | ablation | 0.072255 | 0.17789 | 384 |
| wiki | forward | 0.037199 | 0.21483 | 384 |
| wiki | ig | 0.072499 | 0.17745 | 384 |
| wiki | mask | 0.045781 | 0.31022 | 384 |
| wiki | ordinary | 0.038914 | 0.2238 | 384 |
| wiki | wrap_author8 | 0.03745 | 0.22406 | 384 |

Paired P6 differences and query-cluster intervals are recorded for every comparator. [Exploratory and primary intervals](tables/paired.csv) · [All native outcomes](runs/main)
