# Attainable sufficiency and suppression

For each cardinality we enumerate panel error and factual-class-oriented suppression of all subsets. A nondominated set has no other subset with weakly lower error and weakly higher suppression with at least one strict improvement. The fixed-panel suppression floor is evaluated on the weakest of the three reference values. The feasible fraction is averaged across cardinalities, seeds and the two target links in each dataset.

| dataset | k | feasibility_fraction | optimum | suppression | attainable_suppression | opt_unseen_regret |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | 2 | 0.0892857 | 0.0169351 | -0.0625839 | 0.0616144 | 0.0114926 |
| reddit | 4 | 0.114286 | 0.00289461 | -0.036399 | 0.0615456 | 0.0039049 |
| wiki | 2 | 0.0416667 | 0.00114012 | -0.0333969 | 0.00795924 | 0.0018026 |
| wiki | 4 | 0.0833333 | 0.000122227 | -0.0336743 | 0.00813095 | 0.00136753 |

The maximum suppression and the suppression at the retention optimum answer different questions. A small feasible fraction restricts the joint task on these exact games. It gives no lower bound on native retention for larger pools. Per-game oracle.json contains every frontier vertex. [Exact comparisons](tables/optima.csv)

[figures/04_exact_frontier.png](figures/04_exact_frontier.png)
