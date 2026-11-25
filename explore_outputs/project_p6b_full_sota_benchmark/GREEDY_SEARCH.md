# Complete-neighborhood greedy search

Forward selection starts empty. At each step it considers every unselected coordinate and measures the three-reference objective for all distinct candidate worlds. Backward selection starts full and evaluates all one-coordinate deletions. Ties follow native eligible-coordinate order. Any cardinality that was never reached produces no metric. The respective caps are 65,536 and 2,048 unique evaluations per context; an unaffordable next step is skipped in full.

| dataset | direction | d | contexts | min_reached_size | max_reached_size | total_worlds | worker_seconds | mean_worlds | mean_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | backward | 576 | 16 | 574 | 574 | 27183 | 51.244 | 1698.9 | 3.2027 |
| reddit | backward | 1152 | 16 | 1151 | 1151 | 27052 | 107.12 | 1690.8 | 6.6948 |
| reddit | forward | 576 | 16 | 32 | 32 | 442031 | 1731.7 | 27627 | 108.23 |
| reddit | forward | 1152 | 16 | 32 | 32 | 892106 | 3089.9 | 55757 | 193.12 |
| wiki | backward | 576 | 48 | 573 | 574 | 77235 | 2837.8 | 1609.1 | 59.12 |
| wiki | backward | 1152 | 48 | 1151 | 1151 | 73134 | 1823.9 | 1523.6 | 37.998 |
| wiki | forward | 576 | 48 | 32 | 32 | 1127303 | 25689 | 23485 | 535.19 |
| wiki | forward | 1152 | 48 | 32 | 32 | 2292659 | 35302 | 47764 | 735.47 |

| dataset | method | panel | unseen | suppression | worlds | online_s | settings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P6 | 0.26152 | 0.65054 | 0.30015 | 18 | 0.35304 | 128 |
| reddit | forward | 0.22071 | 0.66688 | 0.30728 | 19673 | 72.944 | 128 |
| wiki | P6 | 0.02694 | 0.21403 | 0.039606 | 18 | 2.2484 | 384 |
| wiki | forward | 0.027613 | 0.23229 | 0.037199 | 16828 | 348.22 | 384 |

[Complete and partial coverage](tables/completion.csv) · [Greedy timing by target k](figures/11.pdf)
