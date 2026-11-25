# Compatibility decisions before model evaluation

The comparison task has 344 raw coordinates, two fixed historical events, an earlier fitting mean per feature and a frozen native pre-sigmoid link logit. Eligibility, timestamps, routing and history remain fixed. Qualification of the shared native oracle governs every row.

| Method | Original object | FEX4 status |
|---|---|---|
| Sussek & Heindorf, TGNNSHAP Feature Explainer | Feature credit within events, with additional timing and node/structure players | Run the pinned authors' two-step feature-solver routine and their KernelExplainer wrapper through a native valuation adapter. Restrict the game to edge attributes and lock candidates structurally. Label as **author-solver port**, not a reproduction of the reported DyGLib Wikipedia leaderboard. |
| Xiong et al., feature-induced information flow / NRM | Relevance of individual events and joint event sets from walks terminating at event features or traversing event-induced messages/embeddings | Direct 344-cell comparison unavailable. The feature-ending relevance aggregates walks for an event. No validated public port delivering the identical reference-dependent signed historical cells was located. |
| Flat KernelSHAP | Shapley approximation for raw features under the declared single-reference coalition game | Run the SHAP library's actual KernelExplainer, identity link and unpenalized regression. Subsets may mix features across events. |
| Integrated Gradients, gradient × difference, midpoint and ablation | Original signed cells or local slopes on a specified operand | Reuse the qualified full-path raw-feature oracle and the same reference and budgets. Midpoint is the FEX3 baseline. |
| MemExplainer and QIEA-TGX | Historical event/subgraph selections or fidelity search | A selected event supplies 172 potential features but no ordering or signed allocation among them. Excluded from the raw-cell leaderboard. |

[Authors' temporal Owen game](https://arxiv.org/html/2604.24078v1#S5.SS2) · [Pinned implementation](https://github.com/ds-jrg/TGNNSHAP/blob/509fdbff363c1023dc6ce54d43f97db0d4a20ac1/Explainers/Shapley4TGNN/Explainer.py#L870-L941) · [Feature-induced event relevance](https://arxiv.org/html/2606.27201v2#S4.SS4)
