# Paired confirmation estimates

The experimental unit is a target query. Average the four budgets and three seeds within each target, calculate the paired difference between methods, then resample 12 whole target IDs 5,000 times. Intervals below are descriptive percentile intervals. Positive numbers favor AGOP secant on both endpoints. Repeated budgets, scores and seeds never increase the query count.

| Comparator | Removal gain [95% CI] | Retention-error reduction [95% CI] |
|---|---|---|
| AGOP projection | +0.0304 [+0.0091, +0.0523] | +0.0100 [-0.0095, +0.0314] |
| Isotropic secant | +0.0001 [-0.0023, +0.0023] | -0.0040 [-0.0085, +0.0005] |
| Midpoint | -0.0028 [-0.0072, +0.0010] | -0.0022 [-0.0066, +0.0017] |
| IG16 | +0.0050 [-0.0063, +0.0186] | -0.0059 [-0.0126, -0.0001] |
| Grad × difference | +0.0082 [-0.0074, +0.0249] | +0.0042 [-0.0092, +0.0170] |
| TGNNSHAP port | +0.0057 [-0.0055, +0.0178] | -0.0068 [-0.0195, +0.0041] |
| KernelSHAP | +0.0031 [-0.0076, +0.0149] | -0.0080 [-0.0174, +0.0005] |
| Ablation | -0.0063 [-0.0164, +0.0034] | -0.0103 [-0.0242, +0.0016] |
| 4-order Owen | +0.0056 [-0.0051, +0.0179] | -0.0070 [-0.0144, -0.0002] |
| Gradient | +0.0856 [+0.0531, +0.1181] | +0.0478 [+0.0187, +0.0758] |
| Gradient covariance | +0.0298 [+0.0127, +0.0483] | +0.0108 [-0.0034, +0.0280] |
| PCA | +0.0497 [+0.0186, +0.0827] | +0.0303 [+0.0050, +0.0563] |
| Reference distance | +0.0523 [+0.0245, +0.0759] | +0.0146 [-0.0082, +0.0366] |

The registered minimum development gain was 0.005 logit with a 0.005 allowance on the other endpoint. Replacing the identity metric by AGOP yielded +0.00011 removal and −0.00401 retention-error reduction in confirmation. Neither improvement over the author temporal solver was established. There was no formal equivalence or noninferiority test. Close means and overlapping intervals do not establish equal fidelity. One temporal network also permits dependence between target clusters; the bootstrap does not cover data-set or architecture variation.

Each held-out target and donor ID was new under the 17 audited registries. Eight target batches overlapped earlier sampled batches and eight of the 24 donors repeated a feature-vector value present in fitting data. These are new temporal predictions in the same stream. [Provenance](audit/cohort.json) · [All paired comparisons including median and target wins](tables/paired_target_bootstrap.csv) · [Independent recomputation](audit/independent_paired.csv)
