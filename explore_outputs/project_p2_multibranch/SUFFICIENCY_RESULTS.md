# Independent retention fidelity

| dataset | k | in_mean | in_worst | out_mean | out_worst | tail90 |
|---|---|---|---|---|---|---|
| reddit | 4 | 0.032106 | 0.0561129 | 0.0767131 | 0.208175 | 0.14756 |
| reddit | 8 | 0.00865466 | 0.0178541 | 0.0575914 | 0.15468 | 0.115921 |
| reddit | 16 | 0.00565366 | 0.0116142 | 0.0516237 | 0.15037 | 0.107285 |
| reddit | 32 | 0.00395847 | 0.00671766 | 0.0257029 | 0.0883425 | 0.0588276 |
| wiki | 4 | 0.00837846 | 0.0166084 | 0.103904 | 0.512935 | 0.304868 |
| wiki | 8 | 0.0034158 | 0.00763825 | 0.0869888 | 0.453996 | 0.259014 |
| wiki | 16 | 0.00173367 | 0.00418522 | 0.0567867 | 0.351942 | 0.151078 |
| wiki | 32 | 0.000504041 | 0.000955503 | 0.0374999 | 0.247369 | 0.102683 |

All four cardinalities were included in the registered endpoint. Costs and errors vary materially by target. The fitted panel consists of three replacements; tail90 over eight unseen draws is descriptive. Full selection results include every control. [All seed, method and query outcomes](tables/all_metrics.csv)
