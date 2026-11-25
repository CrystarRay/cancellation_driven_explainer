# F · Feature attribution and shared search

The common wrapper uses each ranking as its starting prior and ordinary factual-gradient slopes for its exchanges. The panel Owen variant instead uses a separately computed hierarchical Owen allocation for each native panel reference throughout search. Both approaches optimize the same subset objective. Results establish a large benefit from discrete search relative to ranking alone. Changing the initialization signal had smaller and dataset-dependent effects.

Four fresh development links per dataset, one frozen checkpoint per dataset and k = 4, 8, 16, 32. These are descriptive branch measurements. Stage-specific uncertainty is limited by the number of target links.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | ablation | 0.0605783 | 0.096881 | 0.00376078 | 72 | 0 | 0.0611484 |
| reddit | control | 0.0124367 | 0.0969607 | 0.0442398 | 22 | 1 | 0.0398118 |
| reddit | gradient | 0.0634869 | 0.0987752 | 0.00375931 | 1 | 1 | 0.0236105 |
| reddit | ig | 0.0556587 | 0.0990656 | 0.0110585 | 16 | 4 | 0.0501229 |
| reddit | kernel | 0.0583948 | 0.0965904 | 0.0074905 | 162 | 0 | 0.138544 |
| reddit | midpoint | 0.0552418 | 0.0985883 | 0.0106579 | 1 | 1 | 0.0239387 |
| reddit | owen | 0.0580236 | 0.0936185 | 0.00696049 | 1160 | 0 | 0.891091 |
| reddit | owen_panel | 0.00975723 | 0.100495 | 0.0387389 | 2633 | 0 | 1.95796 |
| reddit | wrap_ablation | 0.0125852 | 0.0963702 | 0.0435494 | 94 | 1 | 0.0872331 |
| reddit | wrap_gradient | 0.0124367 | 0.0969607 | 0.0442398 | 23 | 2 | 0.0499387 |
| reddit | wrap_ig | 0.0128368 | 0.0945345 | 0.0402322 | 38 | 5 | 0.0767612 |
| reddit | wrap_kernel | 0.0117492 | 0.0943245 | 0.0423642 | 184 | 1 | 0.165298 |
| reddit | wrap_midpoint | 0.0128347 | 0.0947692 | 0.0402399 | 23 | 2 | 0.0503143 |
| reddit | wrap_owen | 0.0125221 | 0.0942635 | 0.0407601 | 1182 | 1 | 0.917587 |
| wiki | ablation | 0.0222012 | 0.0337931 | -0.0288652 | 72 | 0 | 0.250284 |
| wiki | control | 0.00283737 | 0.0315515 | -0.0426821 | 22 | 1 | 0.143517 |
| wiki | gradient | 0.0232112 | 0.0346254 | -0.0301181 | 1 | 1 | 0.0724444 |
| wiki | ig | 0.0230705 | 0.0329605 | -0.02964 | 16 | 4 | 0.170777 |
| wiki | kernel | 0.0225594 | 0.0324731 | -0.0287682 | 162 | 0 | 0.500654 |
| wiki | midpoint | 0.022771 | 0.0331416 | -0.0293015 | 1 | 1 | 0.0719907 |
| wiki | owen | 0.0225062 | 0.0323293 | -0.0291694 | 1160 | 0 | 3.42244 |
| wiki | owen_panel | 0.00315728 | 0.0303651 | -0.043748 | 1954 | 0 | 5.4248 |
| wiki | wrap_ablation | 0.00289596 | 0.0334665 | -0.0432257 | 94 | 1 | 0.329122 |
| wiki | wrap_gradient | 0.00283737 | 0.0315515 | -0.0426821 | 23 | 2 | 0.150961 |
| wiki | wrap_ig | 0.0029789 | 0.0312845 | -0.0433378 | 38 | 5 | 0.248991 |
| wiki | wrap_kernel | 0.00289437 | 0.0315334 | -0.0430611 | 184 | 1 | 0.579306 |
| wiki | wrap_midpoint | 0.00289104 | 0.0308877 | -0.043065 | 23 | 2 | 0.149819 |
| wiki | wrap_owen | 0.0029789 | 0.0312845 | -0.0433378 | 1182 | 1 | 3.50018 |

Acquisition worlds and backwards are charged to each method even when shared across feature budgets in the benchmark. Native outputs for greedy searches on two confirmation links have smaller statistical coverage. [Implementation audit](LITERATURE_AND_SOTA_AUDIT.md)

[figures/17_attribution.png](figures/17_attribution.png)
