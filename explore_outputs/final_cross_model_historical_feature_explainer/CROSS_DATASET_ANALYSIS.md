# Does the finding transfer across datasets?

For both TGN and TGAT, fitting-panel retention improves versus the primary comparator on both raw datasets. UCI TGAT reverses the comparison, and the UCI TGN difference is inconclusive. Fewer eligible features, engineered activity channels, a different reference distribution and new training all change simultaneously in the extension. Cross-dataset conclusions use within-setting comparisons.

| dataset | model | p6 | other | difference | lo | hi | win_rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | TGN | 0.026657 | 0.030065 | -0.0034079 | -0.0058053 | -0.0015726 | 0.91667 | Supported win |
| wiki | TGAT | 0.071717 | 0.090759 | -0.019043 | -0.028703 | -0.010002 | 0.875 | Supported win |
| reddit | TGN | 0.041375 | 0.04549 | -0.004115 | -0.007044 | -0.0010231 | 0.91667 | Supported win |
| reddit | TGAT | 0.28537 | 0.35754 | -0.072168 | -0.098689 | -0.04735 | 0.91667 | Supported win |
| uci | TGN | 0.114 | 0.10906 | 0.0049403 | -0.00084926 | 0.010873 | 0.33333 | Inconclusive |
| uci | TGAT | 0.13012 | 0.1144 | 0.015725 | 0.0061708 | 0.026011 | 0.33333 | Supported loss |
