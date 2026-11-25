# Opposing singleton effects and subset fidelity

Computed all 72 factual-background singleton removals under three references on five development queries per dataset. The diagnostic measures opposing signed mass in the complement. Within each query regress the endpoint on cancellation after removing variation in k, singleton mass, donor distance, reference indicators and measured complement nonadditivity. Omit nonadditivity as a covariate when it is the outcome. Bootstrap five query slopes per dataset. Slopes are logit changes per unit of cancellation.

| dataset | outcome | beta | low | high | n |
|---|---|---|---|---|---|
| reddit | unseen | -0.022552 | -0.029882 | -0.01447 | 5 |
| reddit | removal | -0.073745 | -0.10691 | -0.040507 | 5 |
| reddit | nonadd | -0.0018322 | -0.007862 | 0.0023323 | 5 |
| wiki | unseen | -0.047267 | -0.10775 | -0.010299 | 5 |
| wiki | removal | -0.0057922 | -0.018063 | 0.0060261 | 5 |
| wiki | nonadd | -8.7486e-05 | -0.00085619 | 0.00057736 | 5 |

Stronger cancellation predicted lower unseen error in these samples. Reddit showed weaker removal as cancellation increased. The results do not establish causation. Small factual-perturbation stability was outside this regression. [Mask-level data](tables/cancellation.csv) · [Examples by retention, removal and cancellation](tables/cancellation_examples.csv)
