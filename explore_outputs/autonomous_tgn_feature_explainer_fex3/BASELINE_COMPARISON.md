# Which explanations competed on the same inputs?

The primary comparison varies two historical edits simultaneously (344 event–coordinate pairs). Each row averages four feature counts, three frozen checkpoints and twelve held-out target links. The two left endpoints use absolute logit change. Equal-dose removal preserves each method's chosen direction while matching perturbation length in dataset coordinates.

| Explanation | Removal ↑ | Retention error ↓ | Equal-dose removal ↑ | Attribution ms |
|---|---:|---:|---:|---:|
| V1, event-corrected midpoint | 0.1843 | 0.2162 | 0.0206 | 29.6 |
| Midpoint gradient × difference | **0.1957** | **0.2119** | 0.0223 | 12.5 |
| Integrated Gradients, 16 points | 0.1852 | 0.2167 | 0.0202 | 92.4 |
| Event-grouped Owen, four sampled orders | 0.1896 | 0.2162 | 0.0210 | 3,135 |
| Individual feature ablation | 0.1929 | 0.2248 | 0.0227 | 762 |
| Gradient × difference | 0.1859 | 0.2356 | 0.0229 | 13.6 |
| Absolute local gradient | 0.1096 | 0.2982 | **0.0376** | 13.5 |
| FEX2 AGOP projection | 0.1521 | 0.2710 | 0.0167 | 13.6 |
| Centered gradient covariance projection | 0.1590 | 0.2743 | 0.0175 | 13.6 |
| PCA projection | 0.1433 | 0.2920 | 0.0091 | 13.5 |
| Absolute reference distance | 0.1174 | 0.3021 | 0.0089 | <0.01 |

Midpoint led the finite removal and retention means. Absolute gradient magnitude led on the equal-length directional intervention. IG16 and four-permutation Owen agreed closely on average full-input faithfulness despite using different allocation rules and computational budgets. The signed ablation score is the independently measured effect of replacing one feature. It does not use removal or retention of its final k-feature group to choose that group.

For each geometry, FEX3 uses FEX2's saved rank-16 raw-feature basis separately on each event's portion of the joint gradient. This tests transfer of the existing feature geometry. It does not fit cross-event covariance. All three consume the original query backward pass. Raw gradients and reference distances have units incompatible with summing them into event logit contributions; the pooled table marks their event-total errors unavailable.

The Owen estimator uses permutations for the fixed-event, feature-replacement game. The published TGNNSHAP algorithm uses a different background/outer game and inner KernelSHAP regression. FEX3 compares a matched feature-coalition baseline and makes no direct superiority claim against the released system. FiF and MemExplainer supply pathway and event relevance under other explanation objects. [Literature and scope](LITERATURE_REVIEW.md) · [All seeds and both levels](tables/by_seed.csv)
