# Reference-Local Historical Feature Explanation for Temporal Graph Neural Networks

The primary comparator was factual-gradient attribution followed by the released common search wrapper. The same 24 held-out links per dataset were used across architectures. P6 lowered mean in-panel sparse-sufficiency error in all four raw-feature cells. On the supplemental UCI representation game the TGAT result favored gradient search and the TGN difference was inconclusive. Three Wikipedia TGN seeds contribute to each link’s average. The intervals below resample links, rather than individual features or reference worlds.

| dataset | model | p6 | other | difference | lo | hi | win_rate | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | TGN | 0.026657 | 0.030065 | -0.0034079 | -0.0058053 | -0.0015726 | 0.91667 | Supported win |
| wiki | TGAT | 0.071717 | 0.090759 | -0.019043 | -0.028703 | -0.010002 | 0.875 | Supported win |
| reddit | TGN | 0.041375 | 0.04549 | -0.004115 | -0.007044 | -0.0010231 | 0.91667 | Supported win |
| reddit | TGAT | 0.28537 | 0.35754 | -0.072168 | -0.098689 | -0.04735 | 0.91667 | Supported win |
| uci | TGN | 0.114 | 0.10906 | 0.0049403 | -0.00084926 | 0.010873 | 0.33333 | Inconclusive |
| uci | TGAT | 0.13012 | 0.1144 | 0.015725 | 0.0061708 | 0.026011 | 0.33333 | Supported loss |

P6 used 18 selection worlds and one backward call. Independently replayed replacement histories gave the final logits. The lower in-panel error did not transfer to a supported unseen-donor improvement in the four raw cases. Greedy and Owen comparisons have different resource and completion regimes; `SOTA_COMPARISON.md` specifies their denominators. The strongest supported contribution is a reproducible reference-local approach to sparse retention across the two original-input datasets and two model families.

Read the [paper](report/report.pdf), [slides](slides/presentation.pdf), [speaker script](slides/speaker_script.md), [paired tables](tables/paired.csv), [coverage matrix](tables/coverage.csv) and [reproduction instructions](REPRODUCE.md).

## Supplemental author-Owen completion

The acquisition cap was extended after the primary analysis while keeping solver settings and every enrolled link fixed. The paired fitting-panel results below apply to that common feature game.

| setting | links | settings | P6 | Owen_search | difference | CI_low | CI_high | worlds_Owen_search | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wikipedia TGN | 24 | 1152 | 0.026657 | 0.030561 | -0.0039036 | -0.0068033 | -0.0016141 | 8693.3 | Supported win |
| Wikipedia TGAT | 24 | 384 | 0.071717 | 0.094574 | -0.022858 | -0.035646 | -0.011214 | 8693.3 | Supported win |
| Reddit TGN | 24 | 384 | 0.041375 | 0.046652 | -0.0052774 | -0.0088289 | -0.0018321 | 8724.6 | Supported win |
| Reddit TGAT | 24 | 384 | 0.28537 | 0.37327 | -0.087893 | -0.12037 | -0.05825 | 8724.6 | Supported win |
| UCI TGN | 24 | 264 | 0.114 | 0.10819 | 0.0058076 | -0.0013731 | 0.013293 | 9705.3 | Inconclusive |
| UCI TGAT | 24 | 264 | 0.13012 | 0.10818 | 0.021946 | 0.011127 | 0.034422 | 9705.4 | Supported loss |
