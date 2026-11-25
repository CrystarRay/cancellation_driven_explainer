# Frozen-predictor comparisons

| dataset | method | in_worst | out_mean | out_worst | suppression | feasible | selection_worlds | backwards | seconds |
|---|---|---|---|---|---|---|---|---|---|
| reddit | ablation | 0.0923097 | 0.0482943 | 0.142608 | 0.0135536 | 0.642857 | 72 | 0 | 0.0646429 |
| wiki | ablation | 0.0427294 | 0.0609869 | 0.336583 | 0.0152568 | 0.611111 | 72 | 0 | 0.236724 |
| reddit | cost_matched_fixed | 0.0258989 | 0.05656 | 0.165755 | 0.0267181 | 0.553571 | 22 | 1 | 0.0341997 |
| wiki | cost_matched_fixed | 0.00754094 | 0.0715183 | 0.396601 | 0.0142241 | 0.560185 | 22 | 1 | 0.104515 |
| reddit | final | 0.0230747 | 0.0529078 | 0.150392 | 0.0208974 | 0.553571 | 26.8214 | 2.71429 | 0.0505643 |
| wiki | final | 0.00734684 | 0.0712949 | 0.391561 | 0.0142447 | 0.564815 | 23.6667 | 2.37037 | 0.148927 |
| reddit | full | 0.0230747 | 0.0529078 | 0.150392 | 0.0208974 | 0.553571 | 26.8214 | 2.71429 | 0.0505643 |
| wiki | full | 0.00734684 | 0.0712949 | 0.391561 | 0.0142447 | 0.564815 | 23.6667 | 2.37037 | 0.148927 |
| reddit | gradient | 0.0932364 | 0.0483917 | 0.137359 | 0.00871746 | 0.642857 | 1 | 1 | 0.00701578 |
| wiki | gradient | 0.0448778 | 0.0617314 | 0.34139 | 0.0151856 | 0.615741 | 1 | 1 | 0.0188169 |
| reddit | greedy6 | 0.0437985 | 0.0643537 | 0.175983 | 0.0245115 | 0.589286 | 22 | 1 | 0.0292558 |
| wiki | greedy6 | 0.00911314 | 0.0761569 | 0.41392 | 0.0146441 | 0.578704 | 22 | 1 | 0.0970432 |
| reddit | ig | 0.0917551 | 0.0470444 | 0.138148 | 0.0124468 | 0.678571 | 16 | 4 | 0.0440566 |
| wiki | ig | 0.0443142 | 0.0615188 | 0.333695 | 0.0161899 | 0.615741 | 16 | 4 | 0.153049 |
| reddit | mask_optimizer | 0.114928 | 0.0800483 | 0.193259 | -0.0176988 | 0.446429 | 28 | 4 | 0.0655405 |
| wiki | mask_optimizer | 0.0439518 | 0.0851286 | 0.402474 | 0.0184123 | 0.509259 | 28 | 4 | 0.206347 |
| reddit | midpoint | 0.0912257 | 0.0496709 | 0.145464 | 0.0100116 | 0.660714 | 1 | 1 | 0.00687732 |
| wiki | midpoint | 0.0444187 | 0.0621501 | 0.338645 | 0.016373 | 0.62037 | 1 | 1 | 0.0187774 |
| reddit | owen | 0.0956379 | 0.0480024 | 0.1429 | 0.00991082 | 0.642857 | 1160 | 0 | 1.00582 |
| wiki | owen | 0.0447259 | 0.0613502 | 0.333083 | 0.0154524 | 0.606481 | 1160 | 0 | 3.93154 |
| reddit | owen_search | 0.0210651 | 0.0625504 | 0.172687 | 0.0221556 | 0.535714 | 2529 | 0 | 2.38538 |
| wiki | owen_search | 0.00484506 | 0.0754295 | 0.393176 | 0.0137823 | 0.574074 | 1837.28 | 0 | 6.27843 |
| reddit | p_fixed40 | 0.0191133 | 0.0561898 | 0.16587 | 0.0233056 | 0.553571 | 40 | 1 | 0.0579564 |
| wiki | p_fixed40 | 0.0066596 | 0.0716305 | 0.396753 | 0.0144019 | 0.564815 | 40 | 1 | 0.185751 |
| reddit | project_p | 0.0254182 | 0.0569158 | 0.166848 | 0.0258039 | 0.553571 | 22 | 1 | 0.0340092 |
| wiki | project_p | 0.00750816 | 0.0710508 | 0.393286 | 0.0142382 | 0.560185 | 22 | 1 | 0.104982 |
| reddit | refresh | 0.021779 | 0.0564019 | 0.164932 | 0.0206326 | 0.553571 | 28 | 3 | 0.0504293 |
| wiki | refresh | 0.00632804 | 0.0694747 | 0.380636 | 0.014401 | 0.569444 | 28 | 3 | 0.168638 |
| reddit | s4 | 0.190385 | 0.111758 | 0.235258 | -0.0470299 | 0.446429 | 7 | 1 | 0.0184747 |
| wiki | s4 | 0.0914017 | 0.112054 | 0.52689 | 0.016136 | 0.597222 | 6.99537 | 1 | 0.0493049 |
| reddit | static | 0.0459591 | 0.0640759 | 0.184786 | 0.0310481 | 0.589286 | 22 | 1 | 0.036957 |
| wiki | static | 0.011055 | 0.0730618 | 0.385812 | 0.0152111 | 0.578704 | 22 | 1 | 0.103404 |

The author TGNNSHAP feature-Owen routine uses fixed-time event groups and the native raw-coordinate valuation. The adapter from Project P was exercised on three donors with 96 inner and up to 550 outer samples. It explains marginal allocation in its game. Owen_search uses three separately computed credit vectors to optimize the same group-selection task. IG uses 16 Gauss–Legendre nodes. Both gradient variants and exact observed-background singleton removal rank absolute fitting-mean credit. S4 optimizes absolute removal. The fixed-k mask and the search controls receive the same three-donor pool. The 40-world fixed control extends the worst-error search; the 22-world trunk may differ from Project P when fallback initializers coincide. The full candidate and final candidate are identical by pruning decision.

A supplementary post-freeze control receives exactly the frozen solver’s number of stages, native worlds and backward calls per query and k. It uses original worst-panel selection and spends its allowed refreshes first. This control receives extra schedule information but never sees withheld logits. Main results were frozen before this diagnostic. Positive gains favor P2.

| dataset | endpoint | mean | median | low | high |
|---|---|---|---|---|---|
| reddit | p2_in_gain | 0.00184463 | -0.000970371 | -0.00380752 | 0.00890261 |
| reddit | p2_out_gain | 0.0034089 | 0.00303525 | 0.000291208 | 0.00685295 |
| wiki | p2_in_gain | -0.000690988 | -0.000272705 | -0.00145424 | -0.000205939 |
| wiki | p2_out_gain | -0.000647454 | 0.00041017 | -0.00328349 | 0.00121248 |

This is an adapted historical-feature benchmark across two frozen predictors. It does not reproduce the original papers’ aggregate metrics or establish a universal SOTA ordering. [Original Project P code audit](../sota_feature_explainer_research/SOTA_REPRODUCTION.md)
