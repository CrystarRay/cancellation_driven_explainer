# Benchmarked attribution algorithms

Each scorer returns one vector in event-major order. Its j-th position in block e pertains to raw Wikipedia feature j of the specified historical event. All group interventions use the same earlier 36-event fitting mean, separately for each donor, and rank absolute scores with deterministic ties. For score estimation, a method can query the model at the points defining its estimator. It never queries the final removal/retention results to rerank explanations.

| Score key | Signed quantity and implementation |
|---|---|
| temporal_owen | The original TGNNSHAP feature routine, with a feature-only native logit valuation adapter. Samples outer event permutations and solves the within-event SHAP regression. |
| kernelshap | Released flat KernelExplainer with the same 344 raw players, fitting mean and identity link. Its coalitions can mix individual features in both rows. |
| ig16 | Sixteen Gauss–Legendre gradient evaluations along the joint raw-input segment, multiplied by the observed-minus-reference vector. Points are batched. |
| gradinput | Observed-point gradient times observed-minus-reference. |
| midpoint | Joint midpoint gradient times observed-minus-reference. This uses one backward pass. |
| gradient | Signed local derivative at the observed input. Magnitudes rank slopes without accounting for distance to reference. |
| ablation | Observed logit minus the logit with one active feature replaced at a time. No sparse group score is used for selection. |
| owen4 | FEX3's four sampled, group-respecting permutations. A separate low-budget Owen approximation. |
| agop, cov, pca | Orthogonally project the observed gradient of each event into 16 fitting directions, then multiply by feature differences. They share the same active coordinates and local gradient. |
| v1 | FEX3 midpoint slope adjusted in an isotropic metric to satisfy both event-total constraints. |
| agop_secant | The same adjustment with a full fitted predictive-gradient metric. This is the primary candidate locked after development. |
| distance | Observed minus reference alone. Checks whether high-distance coordinates suffice. |

The two-player whole-event credit used by both secant methods requires four fixed logits in addition to one midpoint gradient. Neither secant uses the selected top-k group interventions to allocate credit. Gradient slopes and input distance do not have units of attributed logits. Therefore direct absolute credit-error comparisons require attention to estimator units. The feature-level credit study restricts attribution to compatible quantities.

[Code and versions of the published methods](LITERATURE_AND_CODE_AUDIT.md) · [Shared scorer and evaluation](source/harness.py) · [AGOP implementation](source/agop.py)
