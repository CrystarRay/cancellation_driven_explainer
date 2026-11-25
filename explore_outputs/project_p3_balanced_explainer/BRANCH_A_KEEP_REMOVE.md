# A · Joint keep/remove optimization

Each candidate receives native keep and removal measurements. The hard rule minimizes floor shortfall and then retention. The soft rule adds shortfall to retention in logit units. Retention-first lexicographic selection maximizes suppression within one floor unit of the best measured error. The Pareto compromise minimizes maximum coordinate distance from the two-objective ideal on the visited archive. All objectives are also reported separately.

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds |
|---|---|---|---|---|---|---|---|
| reddit | A_hard | 0.10019 | 0.12062 | 0.25333 | 0.04823 | 0.75 | 40 |
| reddit | A_keep | 0.0058677 | 0.075765 | 0.19448 | -0.050932 | 0.25 | 40 |
| reddit | A_pareto | 0.058988 | 0.095044 | 0.21008 | 0.0046482 | 0.5 | 40 |
| reddit | A_retention_first | 0.008299 | 0.075848 | 0.19669 | -0.048299 | 0.25 | 40 |
| reddit | A_soft | 0.072439 | 0.097872 | 0.21535 | 0.023333 | 0.5625 | 40 |
| wiki | A_hard | 0.057592 | 0.0767 | 0.17282 | 0.13167 | 0.75 | 39.25 |
| wiki | A_keep | 0.0037553 | 0.031613 | 0.1028 | 0.081763 | 0.25 | 39.25 |
| wiki | A_pareto | 0.024553 | 0.052491 | 0.12663 | 0.1077 | 0.3125 | 39.25 |
| wiki | A_retention_first | 0.003641 | 0.033896 | 0.1106 | 0.083325 | 0.25 | 39.25 |
| wiki | A_soft | 0.01867 | 0.045343 | 0.12315 | 0.099847 | 0.3125 | 39.25 |

Stronger enforcement generally increased attainment and retention error. The soft rule won the registered tournament among eligible new policies. [Development](tables/dev_summary.csv) · [Selection data](tables/tournament_summary.csv)
