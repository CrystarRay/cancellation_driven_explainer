# A · Balanced subset selection

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | seconds |
|---|---|---|---|---|---|---|
| A_constrained | reddit | 0.0564064 | 0.0654652 | 0.8 | 40 | 0.0521016 |
| A_constrained | wiki | 0.0233878 | 0.0174754 | 0.9 | 40 | 0.175343 |
| A_pareto | reddit | 0.0547522 | 0.0680533 | 0.8 | 40 | 0.0523073 |
| A_pareto | wiki | 0.0249705 | 0.0196165 | 0.95 | 40 | 0.167077 |
| A_suppression | reddit | 0.0650106 | 0.165405 | 0.9 | 40 | 0.0522655 |
| A_suppression | wiki | 0.0387332 | 0.0641851 | 1 | 40 | 0.177337 |
| A_weight | reddit | 0.0520102 | 0.0524103 | 0.8 | 40 | 0.051504 |
| A_weight | wiki | 0.0235518 | 0.0191331 | 0.75 | 40 | 0.170164 |
| P_fixed40 | reddit | 0.0493801 | 0.0119477 | 0.7 | 40 | 0.0452252 |
| P_fixed40 | wiki | 0.0166589 | 0.00519566 | 0.75 | 40 | 0.160273 |
| project_p | reddit | 0.0497187 | 0.0134551 | 0.7 | 22 | 0.0273514 |
| project_p | wiki | 0.0167914 | 0.00523557 | 0.75 | 22 | 0.0939333 |

Each candidate costs three keep and three removal worlds. The constraint uses the least favorable signed class suppression. A_suppression maximizes that quantity. A_weight subtracts it from retained error only as a development comparison. A_pareto adds the suppression-extreme exchange as a second proposal, then applies the floor rule to verified incumbents. The evolving nondominated archive is reconstructed from the same measured proposals. The 40-world retention-only control spends the same logical budget on more masks.

Constraining removal increased floor attainment on both graphs and materially degraded worst-panel retention. Weak removal can be a real limitation when the user wants evidence whose removal suppresses the predicted class. Balanced search did not earn a place in the final retention solver. No claim of simultaneous improvement is supported. [Nondominated masks after each probe](tables/candidate_pareto.csv)
