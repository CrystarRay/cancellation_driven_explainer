# Final elimination on a separate cohort

| dataset | method | panel | unseen | suppression | worlds | back | grad_rows | end_s | peak_kib |
|---|---|---|---|---|---|---|---|---|---|
| reddit | factual_origin | 0.22865 | 0.37921 | 0.1335 | 19 | 1 | 1 | 0.15447 | 1.8694e+06 |
| reddit | full | 0.11544 | 0.35826 | 0.067938 | 18 | 1 | 3 | 0.15963 | 1.8694e+06 |
| reddit | less_depth | 0.12715 | 0.36292 | 0.067915 | 12 | 1 | 3 | 0.14388 | 1.8694e+06 |
| reddit | magnitude | 0.17128 | 0.37526 | 0.04227 | 18 | 1 | 3 | 0.14317 | 1.8694e+06 |
| reddit | no_feedback | 0.14047 | 0.36941 | 0.035915 | 18 | 1 | 3 | 0.15055 | 1.8694e+06 |
| reddit | single_moves | 0.121 | 0.36006 | 0.059489 | 18 | 1 | 3 | 0.15339 | 1.8694e+06 |
| reddit | single_slope | 0.22282 | 0.36819 | 0.13453 | 18 | 1 | 1 | 0.15743 | 1.8694e+06 |
| wiki | factual_origin | 0.030924 | 0.11539 | -0.15559 | 19 | 1 | 1 | 1.2023 | 1.9838e+06 |
| wiki | full | 0.033095 | 0.12377 | -0.16284 | 18 | 1 | 3 | 1.2036 | 1.9838e+06 |
| wiki | less_depth | 0.035004 | 0.12381 | -0.16694 | 12 | 1 | 3 | 1.1618 | 1.9838e+06 |
| wiki | magnitude | 0.037263 | 0.13463 | -0.16579 | 18 | 1 | 3 | 1.1912 | 1.9838e+06 |
| wiki | no_feedback | 0.047047 | 0.13019 | -0.16337 | 18 | 1 | 3 | 1.1986 | 1.9838e+06 |
| wiki | single_moves | 0.034032 | 0.12313 | -0.16308 | 18 | 1 | 3 | 1.197 | 1.9838e+06 |
| wiki | single_slope | 0.038402 | 0.12008 | -0.16334 | 18 | 1 | 1 | 1.2023 | 1.9838e+06 |

Removing a component had to preserve mean panel and unseen fidelity on each dataset within 0.001 and 0.002 logits. Every removal exceeded at least one tolerance. Shortening the search saved six worlds but increased mean Reddit error from 0.1154 to 0.1272. Removing double exchanges looked acceptable on Wikipedia but increased Reddit panel error by about 0.0056. The frozen full and pruned configurations coincide: final pruning saved zero worlds. The earlier refinement had already removed the magnitude fallback. Conditional refresh, fitted secants and beam search never entered the final architecture. Candidate sets are canonicalized and checked against both the current batch and previously measured masks before replay.

[Figure 17](figures/17.png)
