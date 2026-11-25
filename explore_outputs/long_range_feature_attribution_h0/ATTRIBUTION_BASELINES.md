# Methods and attribution quantities

Every method takes the same frozen full-path function, ordered raw coordinates and fixed fitting reference. A positive singleton effect means the observed feature raises the pre-sigmoid logit relative to its replacement, with other cells observed. A positive coalition credit is an allocation of the all-observed versus all-reference contrast under a specified averaging rule. These quantities coincide in an additive game and can differ under interactions. [Scoring and evaluation source](source/benchmark.py)

| Method | Signed quantity | Learned or inherited work |
|---|---|---|
| Observed gradient × difference | Full shared-leaf gradient at observation multiplied by each coordinate’s distance from reference | One reverse evaluation |
| Midpoint × difference | Same operation at the midpoint of the simultaneous path | One reverse evaluation |
| Integrated Gradients | Coordinate-wise path integral along the joint straight line | Gauss–Legendre quadrature, order 16 locked using development only |
| Singleton ablation | Observed-background one-coordinate replacement effect | Remeasured in a separate pass after ranking lock |
| FEX4 AGOP secant | Midpoint credits adjusted to sum to the exact event-level contrast, distributing the residual in proportion to Δx ⊙ MΔx within each event | Locked full raw-feature geometry per checkpoint and native corner logits; no H0 fitting |
| Temporal Owen | Authors’ temporal/feature solver with the FEX4 valuation adapter for these fixed event blocks | 550 outer permutation budget, 408 inner masks per event; event times and structural players fixed |
| KernelSHAP | Unpenalized flat feature coalition regression on the same value function | Fixed 2d+64 mask budget, independent seeded sampling |

Exact Owen and Shapley credits are identical for a single block. The two reported sampled one-event estimates use different draws. Two blocks make Owen and flat Shapley distinct games. The published solver is pinned in FEX4. H0 changes the valuation to continuous historical feature replacement on this checkpoint. The NRM comparison has no qualified compatible signed raw-coordinate implementation. [Inherited compatibility audit](../tgn_feature_explainer_fex4/BASELINE_COMPATIBILITY.md) · [Inherited source](../tgn_feature_explainer_fex4/source/published.py)

On the prespecified development checks, doubling the coalition budget changed score vectors by relative L1 amounts of 0.065–0.137 for Owen and 0.041–0.210 for KernelSHAP. Treat the full-dimensional sampled results as finite-budget estimates. Exact enumeration on six-coordinate subgames verifies the intended credit calculation at that scale. The IG development budget passed the locked residual and vector-doubling tests. The test completeness recheck preserved all failures. [Development IG trials](tables/ig_dev.csv) · [Locked integration budget](locks/ig.json) · [Independent numerical audit](NUMERICAL_VALIDATION.md)
