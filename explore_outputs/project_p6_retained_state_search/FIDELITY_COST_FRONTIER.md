# Retention at bounded compute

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

| dataset | method | cap | panel | unseen | worlds | back | seconds |
|---|---|---|---|---|---|---|---|
| reddit | adaptive | 8 | 0.26755 | 0.6844 | 7 | 1 | 0.051286 |
| reddit | adaptive | 16 | 0.1758 | 0.6622 | 16 | 1 | 0.081862 |
| reddit | adaptive | 24 | 0.15351 | 0.65764 | 22 | 1 | 0.10491 |
| reddit | adaptive | 32 | 0.13662 | 0.66199 | 30.25 | 1 | 0.10183 |
| reddit | adaptive | 48 | 0.13333 | 0.66782 | 37 | 1 | 0.11756 |
| reddit | adaptive | 64 | 0.13294 | 0.66554 | 40 | 1 | 0.11992 |
| reddit | ordinary | 8 | 0.26755 | 0.6844 | 7 | 1 | 0.051132 |
| reddit | ordinary | 16 | 0.1758 | 0.6622 | 16 | 1 | 0.08402 |
| reddit | ordinary | 24 | 0.15351 | 0.65764 | 22 | 1 | 0.10482 |
| reddit | ordinary | 32 | 0.13662 | 0.66199 | 31 | 1 | 0.10949 |
| reddit | ordinary | 48 | 0.12238 | 0.67029 | 46 | 1 | 0.1482 |
| reddit | ordinary | 64 | 0.11083 | 0.66464 | 64 | 1 | 0.18515 |
| reddit | panel | 8 | 0.14224 | 0.70122 | 6 | 1 | 0.12252 |
| reddit | panel | 16 | 0.088609 | 0.66535 | 15 | 1 | 0.077234 |
| reddit | panel | 24 | 0.07442 | 0.67387 | 24 | 1 | 0.11059 |
| reddit | panel | 32 | 0.067723 | 0.67384 | 30 | 1 | 0.13123 |
| reddit | panel | 48 | 0.060973 | 0.68464 | 48 | 1 | 0.15528 |
| reddit | panel | 64 | 0.060389 | 0.68217 | 63 | 1 | 0.18421 |
| wiki | adaptive | 8 | 0.10915 | 0.25983 | 7 | 1 | 0.075668 |
| wiki | adaptive | 16 | 0.071963 | 0.27306 | 14.875 | 1 | 0.12633 |
| wiki | adaptive | 24 | 0.065427 | 0.26942 | 19.75 | 1 | 0.15278 |
| wiki | adaptive | 32 | 0.049318 | 0.26302 | 23.5 | 1 | 0.16884 |
| wiki | adaptive | 48 | 0.04294 | 0.25927 | 26.125 | 1 | 0.17693 |
| wiki | adaptive | 64 | 0.040677 | 0.26872 | 28.375 | 1 | 0.18625 |
| wiki | ordinary | 8 | 0.10915 | 0.25983 | 7 | 1 | 0.074861 |
| wiki | ordinary | 16 | 0.071804 | 0.27352 | 16 | 1 | 0.13332 |
| wiki | ordinary | 24 | 0.065119 | 0.26968 | 22 | 1 | 0.1703 |
| wiki | ordinary | 32 | 0.048781 | 0.26262 | 31 | 1 | 0.21629 |
| wiki | ordinary | 48 | 0.042307 | 0.2579 | 46 | 1 | 0.31036 |
| wiki | ordinary | 64 | 0.040042 | 0.2673 | 64 | 1 | 0.41752 |
| wiki | panel | 8 | 0.063564 | 0.26772 | 6 | 1 | 0.084557 |
| wiki | panel | 16 | 0.044022 | 0.27477 | 15 | 1 | 0.12797 |
| wiki | panel | 24 | 0.03771 | 0.28526 | 24 | 1 | 0.18617 |
| wiki | panel | 32 | 0.035436 | 0.28907 | 30 | 1 | 0.22191 |
| wiki | panel | 48 | 0.029805 | 0.29189 | 48 | 1 | 0.32692 |
| wiki | panel | 64 | 0.026844 | 0.29147 | 63 | 1 | 0.40952 |

The diagnostic curves use 8, 16, 24, 32, 48 or 64 selection-world ceilings at width 1,152 on development data. Derivative rows, batch counts, setup and verification are recorded separately. P6 beats IG3 exchange on the independent task with 18 worlds, one backward and three derivative rows apiece. On Reddit the P6 call took somewhat longer; ordinary single-row exchange was faster on both datasets. P6 did not achieve the registered 20% end-to-end speed improvement over P2 on both datasets. [All independent matched resource comparisons](tables/pairs.csv)

[Figure 10](figures/10.png) · [Figure 11](figures/11.png)
