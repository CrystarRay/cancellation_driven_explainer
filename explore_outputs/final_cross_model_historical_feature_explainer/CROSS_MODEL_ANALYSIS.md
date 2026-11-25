# Does the improvement change with architecture?

Each dataset shares its locked query, candidate and donor manifests between architectures. Within each cell, gain is 1 − mean(P6 error)/mean(gradient-search error). The last three columns compare the TGN gain with the TGAT gain under paired query resampling. These model snapshots differ in optimization, scale and memory behavior. Raw architectural causation cannot be inferred.

| dataset | links | tgn_gain | tgat_gain | difference | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | 24 | 0.09046 | 0.20185 | -0.11139 | -0.20772 | -0.033672 |
| uci | 24 | -0.0453 | -0.13746 | 0.092163 | 0.009599 | 0.19517 |
| wiki | 24 | 0.11335 | 0.20982 | -0.096465 | -0.20398 | 0.0037496 |
