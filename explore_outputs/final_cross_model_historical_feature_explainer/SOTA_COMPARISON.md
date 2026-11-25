# Published feature Owen and objective-matched search

In the earlier P6-B retrospective study the 8/192 adapted author solver plus the shared wrapper completed all 512 settings. The feature hierarchy and native common game define this comparison. P6-B reported supported in-panel wins over the wrapped Owen adapter on both archived settings. Exact forward greedy had lower error on archived Reddit. The following table is historical context only.

| method | reddit | wiki |
| --- | --- | --- |
| P2 | 0.33532 | 0.028971 |
| P4 | 0.42615 | 0.040759 |
| P6 | 0.26152 | 0.02694 |
| forward | 0.22071 | 0.027613 |
| wrap_author8 | 0.35954 | 0.030151 |

### New comparisons

| dataset | model | baseline | links | settings | p6 | other | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | TGAT | forward_high | 2 | 32 | 0.36813 | 0.31883 | Descriptive loss |
| reddit | TGAT | owen_complete_search | 24 | 384 | 0.28537 | 0.37327 | Supported win |
| reddit | TGAT | owen_high_search | 2 | 32 | 0.36813 | 0.53927 | Descriptive win |
| reddit | TGAT | owen_search | 12 | 48 | 0.014454 | 0.014689 | Inconclusive |
| reddit | TGN | forward_high | 2 | 32 | 0.06451 | 0.061428 | Descriptive loss |
| reddit | TGN | owen_complete_search | 24 | 384 | 0.041375 | 0.046652 | Supported win |
| reddit | TGN | owen_high_search | 2 | 32 | 0.06451 | 0.074582 | Descriptive win |
| reddit | TGN | owen_search | 12 | 48 | 0.0027324 | 0.0026058 | Inconclusive |
| uci | TGAT | forward_complete | 24 | 264 | 0.13012 | 0.076484 | Supported loss |
| uci | TGAT | forward_high | 2 | 22 | 0.07752 | 0.058488 | Descriptive loss |
| uci | TGAT | owen_complete_search | 24 | 264 | 0.13012 | 0.10818 | Supported loss |
| uci | TGAT | owen_high_search | 2 | 22 | 0.07752 | 0.046366 | Descriptive loss |
| uci | TGAT | owen_search | 15 | 45 | 0.061624 | 0.044416 | Inconclusive |
| uci | TGN | forward_complete | 24 | 264 | 0.114 | 0.091698 | Supported loss |
| uci | TGN | forward_high | 2 | 22 | 0.074061 | 0.0646 | Descriptive loss |
| uci | TGN | owen_complete_search | 24 | 264 | 0.114 | 0.10819 | Inconclusive |
| uci | TGN | owen_high_search | 2 | 22 | 0.074061 | 0.074708 | Descriptive win |
| uci | TGN | owen_search | 15 | 45 | 0.036302 | 0.035718 | Inconclusive |
| wiki | TGAT | forward_high | 2 | 32 | 0.032762 | 0.017119 | Descriptive loss |
| wiki | TGAT | owen_complete_search | 24 | 384 | 0.071717 | 0.094574 | Supported win |
| wiki | TGAT | owen_high_search | 2 | 32 | 0.032762 | 0.04153 | Descriptive win |
| wiki | TGAT | owen_search | 7 | 28 | 0.016448 | 0.011634 | Descriptive loss |
| wiki | TGN | forward_high | 2 | 32 | 0.012653 | 0.010151 | Descriptive loss |
| wiki | TGN | owen_complete_search | 24 | 1152 | 0.026657 | 0.030561 | Supported win |
| wiki | TGN | owen_high_search | 2 | 32 | 0.012653 | 0.01431 | Descriptive win |
| wiki | TGN | owen_search | 7 | 84 | 0.0026105 | 0.0025737 | Descriptive loss |

The original large-cap reference uses the first two windows, including a single Wikipedia TGN checkpoint. Its available budget exceeds P6’s. The full-cohort acquisition cap can stop before a single complete credit vector. Cost without a returned mask supplies no fidelity ranking. After the pilot, the supplemental extended Owen run used the same 8/192 solver and a 32,768-world cap across all 24 links; high-cap forward greedy was extended to the entire UCI cohort. These comparisons are exploratory. Pairing always uses the completed comparator rows.
