# D · Generalization across reference values

The common panel combines a fitting mean with two empirical donors. We screened the worst, average and upper-half tail risk. Additional panels used conditional donors, diverse donors, large predicted effects or a random expansion with the same number of evaluations. The reference-bank initialization scores all 25 fitting vectors with one factual derivative before native refinement. It gave the best unseen mean among these reference variants on Reddit development. Conditional reference acquisition did not give a consistent improvement over random acquisition. The benchmark uses the common evaluation panel for every variant, so changing the search panel can hurt that endpoint.

Four fresh development links per dataset, one frozen checkpoint per dataset and k = 4, 8, 16, 32. These are descriptive branch measurements. Stage-specific uncertainty is limited by the number of target links.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | D_bank | 0.0126601 | 0.0897386 | 0.0335981 | 22 | 1 | 0.0414391 |
| reddit | D_conditional | 0.048669 | 0.0959265 | 0.032717 | 22 | 1 | 0.0424481 |
| reddit | D_diverse | 0.0638771 | 0.102422 | 0.0290441 | 22 | 1 | 0.0409048 |
| reddit | D_hard | 0.0347912 | 0.0976795 | 0.0241776 | 22 | 1 | 0.0406032 |
| reddit | D_meanonly | 0.0503195 | 0.0931103 | 0.0251195 | 8 | 1 | 0.0331435 |
| reddit | D_random | 0.0414687 | 0.0969571 | 0.0252293 | 22 | 1 | 0.0412824 |
| reddit | D_tail | 0.0127966 | 0.0991602 | 0.0428544 | 22 | 1 | 0.0416457 |
| reddit | D_worst | 0.0137781 | 0.101174 | 0.0394586 | 22 | 1 | 0.0414511 |
| reddit | control | 0.0124367 | 0.0969607 | 0.0442398 | 22 | 1 | 0.0398118 |
| wiki | D_bank | 0.00309301 | 0.0304749 | -0.042798 | 21.8125 | 1 | 0.138066 |
| wiki | D_conditional | 0.0239778 | 0.0324377 | -0.0212563 | 21.625 | 1 | 0.139372 |
| wiki | D_diverse | 0.0213668 | 0.0357828 | -0.0382145 | 21.8125 | 1 | 0.137335 |
| wiki | D_hard | 0.011758 | 0.0334116 | -0.0441292 | 21.8125 | 1 | 0.136984 |
| wiki | D_meanonly | 0.0240117 | 0.0435864 | -0.0233892 | 7.9375 | 1 | 0.102557 |
| wiki | D_random | 0.029572 | 0.0386236 | -0.0150068 | 21.8125 | 1 | 0.136446 |
| wiki | D_tail | 0.00310215 | 0.0307525 | -0.0425092 | 22 | 1 | 0.151558 |
| wiki | D_worst | 0.0034854 | 0.0310526 | -0.0425549 | 22 | 1 | 0.140234 |
| wiki | control | 0.00283737 | 0.0315515 | -0.0426821 | 22 | 1 | 0.143517 |

[REFERENCE_MANIFEST.json](REFERENCE_MANIFEST.json)

[figures/07_references.png](figures/07_references.png)
