# Does measured feedback contribute?

All three exchange variants share candidate addresses, cardinality, initial masks, native evaluation budget, downstream replay and model. Static search changes initialization and timing of proposals. Only uncorrected isolates the intercept update. Relinearize additionally differentiates the current retained mask once for each of three references in both refinement rounds.

| split | method | mean_gain | median_gain | low | high | wins | losses |
|---|---|---|---|---|---|---|---|
| reddit | greedy6 | 0.00827284 | 0.00765526 | 0.00398802 | 0.0139399 | 8 | 0 |
| reddit | relinearize | -0.000912216 | -0.000145108 | -0.00252505 | 6.65486e-06 | 3 | 5 |
| reddit | static | 0.00888054 | 0.00254029 | 0.000810298 | 0.0205804 | 5 | 3 |
| reddit | uncorrected | 0.01141 | 0.00807166 | 0.00624874 | 0.0173481 | 8 | 0 |
| test | greedy6 | 0.000746801 | 0.000110989 | 0.000103474 | 0.0015888 | 12 | 0 |
| test | relinearize | 1.62063e-05 | -5.99584e-08 | -1.85078e-05 | 6.89289e-05 | 4 | 6 |
| test | static | 0.000714268 | 0.000109875 | 9.38115e-05 | 0.00162682 | 12 | 0 |
| test | uncorrected | 0.000782151 | 0.000111207 | 9.79149e-05 | 0.00181946 | 12 | 0 |

The intercept correction improved the primary endpoint on every aggregated Wikipedia and Reddit target relative to its removal. The more expensive derivative refresh achieved a lower mean error on Reddit. Its interval includes zero. No temporal-specific attribution component or learned interaction model is present to ablate.

## Verified incumbent loss versus model queries

| split | masks | worst |
|---|---|---|
| dev | 1 | 0.00201732 |
| dev | 2 | 0.00126104 |
| dev | 4 | 0.000729219 |
| dev | 6 | 0.000717453 |
| reddit | 1 | 0.0641867 |
| reddit | 2 | 0.0272396 |
| reddit | 4 | 0.0123004 |
| reddit | 6 | 0.00979583 |
| test | 1 | 0.00302081 |
| test | 2 | 0.00199377 |
| test | 4 | 0.00105329 |
| test | 6 | 0.000936316 |

Every method has access to the historical replay graph. These experiments isolate optimization feedback. They cannot establish that the local search principle is unique to temporal networks.
