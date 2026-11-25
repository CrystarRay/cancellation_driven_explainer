# Qualification at factual and intervened histories

| dataset | d | state | best_fd_error | largest_fd_error | serial_batch_difference | full_keep_difference |
|---|---|---|---|---|---|---|
| reddit | 72 | factual | 3.0938e-07 | 1.9383e-05 | 9.5367e-07 | 0 |
| reddit | 72 | retained | 2.5044e-06 | 0.00019578 | 9.5367e-07 | 0 |
| reddit | 1152 | factual | 1.5439e-06 | 6.9982e-05 | 1.1921e-06 | 2.3842e-07 |
| reddit | 1152 | retained | 6.8629e-06 | 6.9828e-05 | 1.1921e-06 | 2.3842e-07 |
| wiki | 72 | factual | 6.5283e-13 | 2.244e-11 | 2.931e-14 | 3.0198e-14 |
| wiki | 72 | retained | 2.1473e-13 | 2.9095e-11 | 2.931e-14 | 3.0198e-14 |
| wiki | 1152 | factual | 1.0001e-12 | 4.6961e-11 | 2.3981e-14 | 2.4869e-14 |
| wiki | 1152 | retained | 2.9686e-13 | 1.0805e-11 | 2.3981e-14 | 2.4869e-14 |

The analytic directional derivative is compared with a centered finite difference on raw eligible coordinates at three step sizes. At the retained state, the eligible complement takes fitting-mean values. Complete chronological cold checks cover keep and remove. The final independent replay checks use a new large-width link at every frozen checkpoint.

| dataset | query | seed | serial | batch | parity | cold_keep | cold_remove |
|---|---|---|---|---|---|---|---|
| wiki | 136842 | 11 | 0.054859 | 0.024297 | 1.9984e-15 | 8.8818e-15 | 8.4377e-15 |
| wiki | 136842 | 29 | 0.049425 | 0.022779 | 1.3323e-15 | 4.3743e-14 | 4.3965e-14 |
| wiki | 136842 | 47 | 0.046708 | 0.022104 | 6.6613e-16 | 1.0214e-13 | 1.0103e-13 |
| reddit | 562711 | 0 | 0.053214 | 0.022597 | 1.6689e-06 | 2.3842e-07 | 2.3842e-07 |

Every selected set in every phase was checked for exact cardinality, distinct original coordinates and reconstruction of its native panel metric. Individual attribution values estimate local logit response. They do not constitute a finite-intervention identity. [All perturbation scales](tables/qualification.csv) · [Frozen-model and source lock](locks/freeze.json)
