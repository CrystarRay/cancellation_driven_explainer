# Projected differentiable historical mask

The archived P2 D_mask takes three projected updates with a continuous cardinality constraint. It uses raw historical inputs, the optimization panel and a worst-panel surrogate. The final top-k has exactly k coordinates. Independent hard-mask replay defines the reported method performance. Relaxed error and hard worst-panel error use the same unit.

| dataset | soft | discrete_worst | discrete_mean | back | worlds |
| --- | --- | --- | --- | --- | --- |
| reddit | 0.8372 | 0.75766 | 0.46242 | 4 | 28 |
| wiki | 0.19716 | 0.21229 | 0.13415 | 4 | 28 |

Paired P6 minus discrete mask panel errors and exploratory 95% intervals. reddit -0.20089 [-0.30178, -0.13010], supported win. wiki -0.10721 [-0.14076, -0.07687], supported win

[All soft and discrete cases](tables/mask.csv) · [Frozen implementation](../project_p2_multibranch/source/search.py)
