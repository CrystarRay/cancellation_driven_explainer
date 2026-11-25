# G4 · Fresh targets and paired uncertainty

| dataset | seed | in_worst | out_mean | out_worst | suppression | feasible | selection_worlds |
|---|---|---|---|---|---|---|---|
| reddit | 0 | 0.0230747 | 0.0529078 | 0.150392 | 0.0208974 | 0.553571 | 26.8214 |
| wiki | 11 | 0.00977426 | 0.0563484 | 0.28166 | 0.0409135 | 0.625 | 23.8333 |
| wiki | 29 | 0.00681216 | 0.0844373 | 0.500473 | 0.0113196 | 0.569444 | 24.2917 |
| wiki | 47 | 0.0054541 | 0.073099 | 0.392549 | -0.00949885 | 0.5 | 22.875 |

There were 18 distinct later Wikipedia target links across seeds 11, 29 and 47, and 14 later Reddit links with the fixed TGAT. Queries were distinct from Project P’s registered development and confirmation targets. Each supplied 72 eligible coordinates, three historical events, four k values and eight evaluation donor patterns disjoint in value from all fitting patterns. Eighteen Wikipedia donors were direct-only, 18 mixed and 18 recurrent-only; observed maximum path depths reached 20 and minimum depths of recurrent-only donors reached 18. Reddit has temporal attention but no recurrent GRU memory. Both datasets use one temporal graph. Seed and k repetitions are dependent.

Whole-target percentile bootstrap intervals use 10,000 draws, keeping all seeds, budgets and replacements together. The coarser interval resamples adjacent chronological target pairs. Gains for error are competitor minus final. Gains for feasibility and signed suppression are final minus competitor. Positive values favor P2. These intervals describe conditional target sampling within the observed graphs and do not establish population variation across graph datasets.

| dataset | metric | n | gain | median | low | high | block_low | block_high | wins | losses | ties |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | in_worst | 14 | 0.00234347 | -0.000728428 | -0.00407103 | 0.0104539 | -0.00198739 | 0.00743914 | 6 | 8 | 0 |
| reddit | out_mean | 14 | 0.00400803 | 0.00134326 | 0.000481766 | 0.00794237 | 0.0012294 | 0.00702771 | 10 | 4 | 0 |
| reddit | out_worst | 14 | 0.0164557 | 0.0142273 | 0.00590148 | 0.0283963 | 0.00543923 | 0.0267464 | 10 | 4 | 0 |
| reddit | minsup | 14 | -0.0021521 | -0.00169778 | -0.00631492 | 0.00227577 | -0.00549056 | 0.0013667 | 4 | 10 | 0 |
| reddit | feasible | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| wiki | in_worst | 18 | 0.000161324 | -0.00017533 | -0.000254427 | 0.000695703 | -0.000189436 | 0.000587371 | 5 | 13 | 0 |
| wiki | out_mean | 18 | -0.000244126 | 0.000284037 | -0.00292962 | 0.00205902 | -0.00354864 | 0.00230782 | 12 | 6 | 0 |
| wiki | out_worst | 18 | 0.00172521 | 0.00127435 | -0.0228982 | 0.0296879 | -0.028949 | 0.0305299 | 9 | 9 | 0 |
| wiki | minsup | 18 | -0.00043713 | -4.27662e-05 | -0.00170271 | 0.000775991 | -0.00167198 | 0.000727377 | 9 | 9 | 0 |
| wiki | feasible | 18 | 0.00462963 | 0 | 0 | 0.0138889 | 0 | 0.0138889 | 1 | 0 | 17 |

The balanced primary endpoint failed on both datasets under the prespecified absolute margins and uncertainty rule. The alternative unseen-reference endpoint passed on Reddit against Project P and did not pass on Wikipedia. This distinction was retained after the equal-call diagnostic. [All pairwise contrasts](tables/paired_intervals.csv)
