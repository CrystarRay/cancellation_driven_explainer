# A transfer failure and its scope

The largest Reddit TGAT P6-minus-P2 unseen error on the registered grid occurs at query 594697, width 1152, k=32. Mean held-out errors are 1.33521 for P6 and 0.92260 for P2. Figure 19 shows all eight donors. This deliberately selected extreme illustrates failure and supplies no prevalence estimate.

| dataset | model | mean_jaccard | minimum | repeated_equal |
| --- | --- | --- | --- | --- |
| reddit | TGAT | 0.13892 | 0 | True |
| reddit | TGN | 0.15714 | 0.066667 | True |
| uci | TGAT | 0.41818 | 0.33333 | True |
| uci | TGN | 0.42533 | 0.23077 | True |
| wiki | TGAT | 0.2686 | 0 | True |
| wiki | TGN | 0.42489 | 0.066667 | True |

The second fitting-panel diagnostic holds the model and query fixed and changes two empirical fitting donors. Exact repeatability with the same fitting panel coexists with sensitivity to the explanation question. Deep recurrent-only candidates, arbitrary history edits and additional model training seeds remain outside the present design.
