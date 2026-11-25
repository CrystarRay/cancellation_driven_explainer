# G1 · Development tournament

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | eligible | relative_unseen | mean_worlds | latency |
|---|---|---|---|---|
| gradient | False | 0.864947 | 1 | 0.011564 |
| B_mean | False | 0.934463 | 8 | 0.0421941 |
| B_average | True | 0.935121 | 22 | 0.0660317 |
| B_proxy | False | 0.939049 | 22 | 0.0674068 |
| B_challenger | True | 0.960583 | 22 | 0.0589047 |
| refresh | True | 0.979695 | 28 | 0.100159 |
| C_conditional | True | 0.981635 | 27.7 | 0.100241 |
| B_random5 | False | 0.985066 | 36 | 0.0879047 |
| E_pairs | True | 0.985368 | 22 | 0.0626095 |
| B_conditional | False | 0.986047 | 22 | 0.0663469 |
| B_hard | False | 0.987766 | 22 | 0.0653887 |
| P_fixed40 | True | 0.992649 | 40 | 0.102749 |
| C_three | True | 0.993728 | 28 | 0.0789081 |
| C_diverse | True | 0.996441 | 22 | 0.0643237 |
| project_p | True | 1 | 22 | 0.0606423 |
| F_stop | True | 1.00492 | 19.45 | 0.0529383 |
| E_random | False | 1.00764 | 22 | 0.0619561 |
| greedy6 | False | 1.05909 | 22 | 0.0582212 |
| static | False | 1.062 | 22 | 0.0633806 |
| B_diverse | False | 1.07816 | 22 | 0.0643747 |
| D_hybrid | False | 1.1004 | 37 | 0.137809 |
| A_weight | False | 1.22435 | 40 | 0.110834 |
| A_constrained | False | 1.26368 | 40 | 0.113722 |
| A_pareto | False | 1.29417 | 40 | 0.109692 |
| D_mask | False | 1.60073 | 28 | 0.119641 |
| A_suppression | False | 1.80715 | 40 | 0.114801 |

The screen requires floor-attainment rate within 10 percentage points of Project P and limits the increase in common-panel worst retention. Among eligible variants B_average had the best relative unseen-error score, weighting both datasets equally. Each development graph contributes five links. This comparison selected one complete solver before the later combination and pruning cohorts were read. The unconstrained per-query solver qualified as a *population operating point* under these screens; it does not guarantee the floor on every example.
