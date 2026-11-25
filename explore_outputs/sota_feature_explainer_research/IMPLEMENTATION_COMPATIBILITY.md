# Compatibility ledger

| Implementation | Status | Output used |
|---|---|---|
| TGNNSHAP feature, supported TGAT | Original-host qualified example, reduced MC budget | Original author feature and structural/timing records |
| TGNNSHAP feature on common predictors | Qualified native adapter using author solver | Event-specific feature Owen credits |
| MemExplainer graph-sum TGN | Original attribution-body example, locally trained archived weights | Event scores only |
| Feature-induced Information Flow / NRM | Unavailable for this benchmark | No numeric comparison |
| Flat KernelSHAP | Library solver on native valuation | Flat coordinate Shapley estimates |
| IG16, observed and midpoint gradients, singleton ablation | Independent implementations on full native feature graph | Path allocations, local estimates and finite singleton effects respectively |
| Sigmoid mask | Independent GNNExplainer-style adaptation | Optimized continuous mask projected to exactly k addresses |
| Forward/backward native greedy | Independent objective-matched greedy and SIS adaptations | Fixed-k worst-panel retention |
| S4 iterative search | Existing gradient-guided variant | Removal-oriented sparse subsets |
| GraphLIME, GraphSVX, temporal motif/counterfactual methods | Literature-only comparisons | Their original games require different players or models |

All measured common-game methods receive the identical candidate list, target logit and model checkpoint in a given world. Single-reference rankings use fitting-mean credits. Multi-reference rankings use average absolute credits across the three registered references. Search variants reuse native probes as described in the benchmark. [Literature audit](LITERATURE_AUDIT.md)
