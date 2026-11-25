# Withheld-reference fidelity

Eight withheld value-disjoint vectors are evaluated after the mask is fixed. Tail loss averages the two largest errors, and the transfer gap is unseen mean minus fitting-panel mean.

| dataset | method | unseen | tail | out_worst | out_var | gap | settings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.61054 | 1.2779 | 1.5676 | 0.32135 | 0.27522 | 128 |
| reddit | P4 | 0.62213 | 1.3112 | 1.6028 | 0.34157 | 0.19598 | 128 |
| reddit | P6 | 0.65054 | 1.3422 | 1.62 | 0.34018 | 0.38901 | 128 |
| reddit | ablation | 0.7284 | 1.4345 | 1.704 | 0.36308 | 0.071917 | 128 |
| reddit | forward | 0.66688 | 1.3616 | 1.6361 | 0.34427 | 0.44617 | 128 |
| reddit | ig | 0.71364 | 1.4054 | 1.681 | 0.34903 | 0.065307 | 128 |
| reddit | mask | 0.67085 | 1.3372 | 1.6141 | 0.31905 | 0.20844 | 128 |
| reddit | ordinary | 0.63576 | 1.3251 | 1.6208 | 0.34632 | 0.21797 | 128 |
| reddit | wrap_author8 | 0.62197 | 1.2876 | 1.5809 | 0.32355 | 0.26243 | 128 |
| wiki | P2 | 0.21441 | 0.54835 | 0.77349 | 0.13222 | 0.18544 | 384 |
| wiki | P4 | 0.20542 | 0.53373 | 0.75172 | 0.12528 | 0.16466 | 384 |
| wiki | P6 | 0.21403 | 0.5443 | 0.77156 | 0.13166 | 0.18709 | 384 |
| wiki | ablation | 0.21177 | 0.55379 | 0.77598 | 0.13387 | 0.083969 | 384 |
| wiki | forward | 0.23229 | 0.56629 | 0.78353 | 0.12728 | 0.20468 | 384 |
| wiki | ig | 0.21213 | 0.55714 | 0.78037 | 0.1348 | 0.085719 | 384 |
| wiki | mask | 0.25101 | 0.58186 | 0.77463 | 0.11786 | 0.11686 | 384 |
| wiki | ordinary | 0.21347 | 0.54884 | 0.77551 | 0.13138 | 0.18256 | 384 |
| wiki | wrap_author8 | 0.21283 | 0.544 | 0.76564 | 0.13038 | 0.18268 | 384 |

Paired P6 differences and query-cluster intervals are recorded for every comparator. [Exploratory and primary intervals](tables/paired.csv) · [All native outcomes](runs/main)
