# An exact constraint on keep and remove effects

Let T = y − y(all replaced), K = y − y(keep S), R = y − y(remove S), and η = K + R − T. The complement interaction η is measured under the same reference and frozen model. Hence R = T − K + η. Requiring sR ≥ τ implies the following necessary inequality for the particular mask.

|K| ≥ max(0, τ − sT − |η|).

When the oriented total-pool effect is small or negative and complement nonadditivity is small, a subset cannot simultaneously attain arbitrarily low retention error and positive suppression. The bound uses the observed interaction of that mask. It cannot certify that every k-subset is infeasible. The post-freeze audit recomputed all-replaced logits without changing any decisions.

| dataset | opposite | positive_bound | abs_eta | bound_if_feasible |
|---|---|---|---|---|
| reddit | 0.40476 | 0.3869 | 0.012971 | 0.022226 |
| wiki | 0.42857 | 0.45437 | 0.002291 | 0.030781 |

The first two columns are fractions. The last two are logit magnitudes. These are dependent panel observations, not independent queries. [Native decomposition](tables/native_conflict.csv)
