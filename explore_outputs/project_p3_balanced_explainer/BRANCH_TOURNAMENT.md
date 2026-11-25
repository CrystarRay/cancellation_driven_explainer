# Selection cohort tournament

Four new links per dataset and all four feature budgets were used for this stage. Eligible new policies used at most 40 worlds and three backwards. The selector sums within-dataset ranks for unseen mean, panel mean and floor attainment, then averages across datasets. The reported rank column is the sum of the three ranks averaged over datasets. The tournament chooses among new policies, with P2 and earlier methods as external benchmarks.

| method | rank | worlds |
|---|---|---|
| A_soft | 21.25 | 39.625 |
| A_keep | 21.75 | 39.625 |
| A_pareto | 21.75 | 39.625 |
| A_retention_first | 22.75 | 39.625 |
| D_beam | 24.75 | 39.438 |
| E_hybrid | 27.5 | 40 |
| C_conditional | 28.5 | 39.812 |
| D_refresh | 29 | 30.625 |
| D_conditional | 30 | 30.25 |
| C_population | 32 | 39.625 |

P2 already had lower retention errors than the winning new policy. The soft constraint advanced for its suppression tradeoff. [Complete measurements](tables/tournament_summary.csv)
