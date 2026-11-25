# Paired inference on historical target links

The primary comparator and endpoint were named before baseline acquisition. Repeated checkpoints, feature budgets, widths and donors stay inside the link. Twelve thousand paired link-bootstrap draws give the mean-difference intervals. Adjacent groups of four chronological links provide a sensitivity analysis with only four blocks per dataset. Shared graph histories limit population inference. The study also requires the observed difference to reach 0.001 logit in magnitude.

An additional exploratory sign-flip analysis controls familywise error across the 15 prespecified panel comparators per dataset using Holm adjustment. It assumes approximately symmetric link effects and cannot eliminate dependence from shared graph histories. [Familywise sensitivity](tables/secondary_holm.csv)

| dataset | links | difference | median | win_pct | lo95 | hi95 | lo975 | hi975 | block_lo | block_hi | relative_to_logit | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | 16 | -0.09802 | -0.081244 | 93.75 | -0.15244 | -0.057709 | -0.16235 | -0.054307 | -0.13213 | -0.067913 | -0.025041 | Supported win |
| wiki | 16 | -0.0032105 | -0.0023642 | 100 | -0.0047498 | -0.0018783 | -0.0050246 | -0.0017269 | -0.0044596 | -0.0019613 | -0.00067663 | Supported win |

The primary pair uses the 97.5% interval for the two dataset tests. Other method, width, latency and metric comparisons have nominal exploratory 95% coverage. A win count across related methods does not supply an additional independent test. The held-out donor and training-panel outcomes estimate distinct intervention games. [All paired results](tables/paired.csv) · [Cohort IDs](locks/cohorts.json)
