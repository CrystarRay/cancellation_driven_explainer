# Cardinality-budgeted mechanism search

Completed, audited; **only Reddit TGAT beats all four competitors in confirmation mean**.
The four-cell goal is not achieved. Both candidate versions and all negative results are retained.
See [complete table and audit](../runs/qiea_cross_model_v2/REPORT.md),
[CSV](../runs/qiea_cross_model_v2/fidelity_confirmation.csv), and [frozen protocol](PROTOCOL.md).
`balanced_search.py` distributes the same initial surrogate budget over deletion sizes.
Native query correction and all models/baselines are inherited unchanged from cross_model_v1.
All 80 v2 explanations replay exactly; four search tests and the N200/cap20 coverage check pass.
This is multiple-version exploratory evaluation on fixed samples, not a stable SOTA claim.
Frozen output paths refuse overwrites. No training or background jobs remain.
