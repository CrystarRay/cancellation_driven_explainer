# Main sparse sufficiency

Table 2 covers the four original-channel games. An asterisk marks partial coverage; compare partial methods against P6 on identical rows in `tables/paired.csv`. Unmarked means include all prespecified links, widths, k and seeds.

| Method | Wikipedia TGN | Wikipedia TGAT | Reddit TGN | Reddit TGAT |
| --- | --- | --- | --- | --- |
| P6 | 0.02666 | 0.07172 | 0.04137 | 0.28537 |
| P2 | 0.02855 | 0.07584 | 0.04426 | 0.34169 |
| P4 | 0.03598 | 0.09340 | 0.05768 | 0.44377 |
| Gradient | 0.10185 | 0.20756 | 0.10736 | 0.57967 |
| Midpoint | 0.10056 | 0.20141 | 0.10675 | 0.54149 |
| IG16 | 0.10070 | 0.19702 | 0.10729 | 0.54205 |
| Singleton | 0.10124 | 0.19064 | 0.10846 | 0.55862 |
| Mask | 0.11145 | 0.21137 | 0.11518 | 0.38189 |
| Gradient + search | 0.03007 | 0.09076 | 0.04549 | 0.35754 |
| IG + search | 0.03012 | 0.08918 | 0.04556 | 0.35188 |
| Singleton + search | 0.03024 | 0.09399 | 0.04551 | 0.35596 |
| Owen | 0.01504 * | 0.03206 * | 0.01650 * | 0.04390 * |
| Owen + search | 0.00257 * | 0.01163 * | 0.00261 * | 0.01469 * |
| Forward greedy | 0.00635 * | 0.01321 * | 0.00444 * | 0.01494 * |
| Backward greedy | — | — | — | — |
| Random | 0.17358 | 0.30295 | 0.14711 | 0.64792 |
| Recency | 0.16096 | 0.28953 | 0.14315 | 0.63802 |
| Appearances | 0.16467 | 0.29218 | 0.14209 | 0.64085 |
| 1-path Owen | 0.10106 | 0.19423 | 0.10795 | 0.54310 |
| 1-path + search | 0.03006 | 0.08782 | 0.04571 | 0.35392 |
| Forward (high cap) | 0.01015 * | 0.01712 * | 0.06143 * | 0.31883 * |
| Owen (high cap) | 0.06539 * | 0.24827 * | 0.12991 * | 0.74478 * |
| Owen + search (high cap) | 0.01431 * | 0.04153 * | 0.07458 * | 0.53927 * |
| Owen (extended) | 0.10275 | 0.21219 | 0.11377 | 0.60490 |
| Owen + search (extended) | 0.03056 | 0.09457 | 0.04665 | 0.37327 |
| Forward (extended) | — | — | — | — |

### Table 3. UCI derived-channel representation interventions

| Method | UCI TGN | UCI TGAT |
| --- | --- | --- |
| P6 | 0.11400 | 0.13012 |
| P2 | 0.09977 | 0.09891 |
| P4 | 0.11338 | 0.11245 |
| Gradient | 0.19267 | 0.19432 |
| Midpoint | 0.17688 | 0.17472 |
| IG16 | 0.17610 | 0.16542 |
| Singleton | 0.18838 | 0.17948 |
| Mask | 0.19210 | 0.19131 |
| Gradient + search | 0.10906 | 0.11440 |
| IG + search | 0.10783 | 0.10582 |
| Singleton + search | 0.10715 | 0.11021 |
| Owen | 0.06455 * | 0.08214 * |
| Owen + search | 0.03572 * | 0.04442 * |
| Forward greedy | 0.09291 * | 0.07768 * |
| Backward greedy | 0.02727 * | 0.02494 * |
| Random | 0.29213 | 0.34042 |
| Recency | 0.25638 | 0.26740 |
| Appearances | 0.25502 | 0.31208 |
| 1-path Owen | 0.18758 | 0.18484 |
| 1-path + search | 0.10814 | 0.11443 |
| Forward (high cap) | 0.06460 * | 0.05849 * |
| Owen (high cap) | 0.11284 * | 0.08216 * |
| Owen + search (high cap) | 0.07471 * | 0.04637 * |
| Owen (extended) | 0.17621 | 0.17240 |
| Owen + search (extended) | 0.10819 | 0.10818 |
| Forward (extended) | 0.09170 | 0.07648 |

Use `tables/per_width.csv`, `per_k.csv`, `per_seed.csv`, `per_link.csv` and `by_width_budget.csv` for disaggregations. `performance.csv` includes means, medians, runtimes and coverage.
