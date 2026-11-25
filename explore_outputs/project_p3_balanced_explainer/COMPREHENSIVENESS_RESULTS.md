# Suppression and absolute displacement

P3 raised attainment over P2 by 13.10 percentage points on Wikipedia and 39.29 on Reddit. Mean signed suppression increased while mean absolute removal decreased on both datasets. The same perturbation can move the prediction further in the direction of its factual class, which explains why unsigned movement is a different endpoint.

| dataset | method | suppression | minimum | attain | absolute | out_suppression |
|---|---|---|---|---|---|---|
| reddit | P2 | 0.055845 | -0.026943 | 0.23214 | 0.10824 | 0.063559 |
| reddit | P3 | 0.083387 | 0.038662 | 0.625 | 0.086405 | 0.065742 |
| reddit | matched_policy | 0.089217 | 0.045361 | 1 | 0.089217 | 0.069458 |
| reddit | project_p | 0.055531 | -0.022553 | 0.23214 | 0.10389 | 0.058765 |
| wiki | P2 | -0.0028909 | -0.058025 | 0.28571 | 0.059217 | 0.0051931 |
| wiki | P3 | 0.023591 | -0.00082206 | 0.41667 | 0.035569 | 0.018119 |
| wiki | matched_policy | 0.029424 | 0.0038771 | 0.69048 | 0.035503 | 0.022535 |
| wiki | project_p | -0.0029158 | -0.058229 | 0.28571 | 0.058823 | 0.004392 |

[Query-cluster intervals](tables/paired.csv)
