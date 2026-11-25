# Objective-matched search and attribution baselines

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | 0.51168 | 0.39988 | 0.72023 | 0.62591 | 1.3026 | 0.25617 | 0.40543 | 18 | 1 | 3 | 0.051175 | 0.14034 |
| reddit | P2 | 0.41625 | 0.33532 | 0.58179 | 0.61054 | 1.2779 | 0.39462 | 0.52031 | 25.305 | 2.1172 | 4.3516 | 0.068448 | 0.15761 |
| reddit | P4 | 0.5806 | 0.42615 | 0.78474 | 0.62213 | 1.3112 | 0.19472 | 0.37232 | 18.953 | 1 | 1 | 0.067619 | 0.15678 |
| reddit | P6 | 0.3626 | 0.26152 | 0.44824 | 0.65054 | 1.3422 | 0.30015 | 0.44169 | 18 | 1 | 3 | 0.056533 | 0.14569 |
| reddit | ordinary | 0.56299 | 0.4178 | 0.75914 | 0.63576 | 1.3251 | 0.20089 | 0.37485 | 19 | 1 | 1 | 0.048066 | 0.13723 |
| wiki | IG3_exchange | 0.051797 | 0.029965 | 0.060294 | 0.21161 | 0.54334 | 0.039108 | 0.224 | 18 | 1 | 3 | 0.31199 | 1.1391 |
| wiki | P2 | 0.053903 | 0.028971 | 0.059191 | 0.21441 | 0.54835 | 0.038079 | 0.22239 | 26.453 | 2.5052 | 5.5156 | 0.50169 | 1.3288 |
| wiki | P4 | 0.083415 | 0.040759 | 0.083791 | 0.20542 | 0.53373 | 0.045163 | 0.21394 | 18.961 | 1 | 1 | 0.29253 | 1.1197 |
| wiki | P6 | 0.048341 | 0.02694 | 0.051954 | 0.21403 | 0.5443 | 0.039606 | 0.22251 | 18 | 1 | 3 | 0.31518 | 1.1423 |
| wiki | ordinary | 0.05407 | 0.030917 | 0.062414 | 0.21347 | 0.54884 | 0.038914 | 0.2238 | 18.953 | 1 | 1 | 0.2751 | 1.1022 |

| dataset | d | method | k | panel | unseen | suppression | worlds | grad_rows | end_s |
|---|---|---|---|---|---|---|---|---|---|
| reddit | 576 | P2 | 15 | 0.14746 | 0.39631 | 0.17831 | 26.5 | 5.5 | 0.4692 |
| reddit | 576 | P6 | 15 | 0.1651 | 0.44054 | 0.19427 | 18 | 3 | 0.43611 |
| reddit | 576 | ablation | 15 | 0.81203 | 0.71891 | -0.49578 | 576 | 0 | 0.84276 |
| reddit | 576 | gradient | 15 | 0.83033 | 0.73587 | -0.50767 | 1 | 1 | 0.28901 |
| reddit | 576 | greedy | 6 | 0.27903 | 0.46083 | 0.25727 | 4432 | 0 | 6.0851 |
| reddit | 576 | ig | 15 | 0.82566 | 0.70174 | -0.50303 | 16 | 16 | 0.3966 |
| reddit | 576 | perm | 15 | 0.76581 | 0.68811 | -0.44006 | 1126 | 0 | 1.4353 |
| reddit | 576 | perm_guided | 15 | 0.15508 | 0.44232 | 0.14636 | 1515 | 0 | 2.0467 |
| reddit | 1152 | P2 | 15 | 0.3499 | 0.48987 | -1.0034 | 25.75 | 4.75 | 0.14425 |
| reddit | 1152 | P6 | 15 | 0.37018 | 0.42769 | -1.0936 | 18 | 3 | 0.12834 |
| reddit | 1152 | ablation | 15 | 1.1007 | 0.93764 | -1.5909 | 1152 | 0 | 1.7597 |
| reddit | 1152 | gradient | 15 | 1.2275 | 1.0318 | -1.6515 | 1 | 1 | 0.084886 |
| reddit | 1152 | greedy | 4 | 0.46569 | 0.63119 | -0.84569 | 6250 | 0 | 9.6951 |
| reddit | 1152 | ig | 15 | 1.1586 | 0.94964 | -1.651 | 16 | 16 | 0.128 |
| reddit | 1152 | perm | 15 | 0.90122 | 0.81587 | -1.2994 | 2258 | 0 | 3.3453 |
| reddit | 1152 | perm_guided | 15 | 0.36995 | 0.55806 | -0.83364 | 3155 | 0 | 4.7864 |
| wiki | 576 | P2 | 15 | 0.0024076 | 0.016312 | 0.019948 | 28 | 7 | 1.332 |
| wiki | 576 | P6 | 15 | 0.0020707 | 0.017307 | 0.020141 | 18 | 3 | 1.2465 |
| wiki | 576 | ablation | 15 | 0.007303 | 0.019435 | 0.014485 | 576 | 0 | 4.4041 |
| wiki | 576 | gradient | 15 | 0.0068701 | 0.019895 | 0.015767 | 1 | 1 | 1.1619 |
| wiki | 576 | greedy | 6 | 0.00042296 | 0.035303 | 0.013299 | 3949 | 0 | 16.059 |
| wiki | 576 | ig | 15 | 0.0095655 | 0.021102 | 0.012447 | 16 | 16 | 1.3202 |
| wiki | 576 | perm | 15 | 0.01041 | 0.02117 | 0.01157 | 1134 | 0 | 6.0828 |
| wiki | 576 | perm_guided | 15 | 0.0017342 | 0.017356 | 0.018631 | 1351 | 0 | 7.0393 |
| wiki | 1152 | P2 | 15 | 0.0092463 | 0.030707 | 0.026909 | 25.75 | 4.75 | 1.583 |
| wiki | 1152 | P6 | 15 | 0.010091 | 0.032953 | 0.034009 | 18 | 3 | 1.4141 |
| wiki | 1152 | ablation | 15 | 0.018908 | 0.023993 | 0.0099107 | 1152 | 0 | 8.2032 |
| wiki | 1152 | gradient | 15 | 0.019075 | 0.024133 | 0.010263 | 1 | 1 | 1.1619 |
| wiki | 1152 | greedy | 4 | 0.011196 | 0.039752 | 0.020402 | 5309 | 0 | 30.424 |
| wiki | 1152 | ig | 15 | 0.020594 | 0.023814 | 0.0075155 | 16 | 16 | 1.5967 |
| wiki | 1152 | perm | 15 | 0.020446 | 0.025342 | 0.0075798 | 2264 | 0 | 13.281 |
| wiki | 1152 | perm_guided | 15 | 0.0098 | 0.027859 | 0.028088 | 2683 | 0 | 15.615 |

The costly panel uses the first confirmation link per dataset and one checkpoint each. The pinned TGNNSHAP author solver exceeded its 8,192-world reference acquisition cap. The separately named perm_guided competitor estimates hierarchical Owen values along two random event-block permutations per reference, then uses them inside a native objective-matched exchange search. Its attribution game is the same historical raw-coordinate replacement game, but its estimator differs from the original author implementation. On these two links its average panel error was slightly lower than P6; mean resource use was thousands of selection worlds. Neither a ranking-only comparison nor these two cases establish general superiority over TGNNSHAP. [Prior solver qualification and original sources](../project_p5_large_scale_feature_benchmark/SOTA_IMPLEMENTATIONS.md)

Exact singleton evaluation costs d worlds. Exhaustive greedy is reported only for completed k. The table’s k column is the mean available budget and greedy coverage can differ. Rank-based baselines allocate different mathematical quantities. IG16 uses sixteen differentiated worlds in four backward calls. IG3_exchange is a matched search control using three-point quadrature, one batched backward and measured residual exchange. [All caps and greedy completions](tables/capacity.csv)

[Figure 18](figures/18.png)
