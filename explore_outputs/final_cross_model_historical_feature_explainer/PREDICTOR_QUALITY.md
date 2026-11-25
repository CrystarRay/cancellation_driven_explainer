# Chronological link prediction

Each checkpoint was scored on 256 temporally spaced positives and 256 training-destination corruptions in each of validation and test. A corrupted destination differs from its corresponding positive. Other true links are possible in implicit negative sampling. Accuracy uses zero logit on the balanced sample. Lists of link IDs, corrupted destinations, raw logits and score quantiles accompany every checkpoint.

| dataset | model | seed | auc | ap | accuracy | median_logit |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | TGAT | 0 | 0.97493 | 0.97462 | 0.91602 | -0.34724 |
| reddit | TGN | 0 | 0.96272 | 0.96019 | 0.83594 | 2.0005 |
| uci | TGAT | 7821 | 0.82599 | 0.82902 | 0.73438 | 0.41516 |
| uci | TGN | 7821 | 0.81821 | 0.81951 | 0.72461 | 0.38969 |
| wiki | TGAT | 0 | 0.95406 | 0.95856 | 0.87695 | -0.44049 |
| wiki | TGN | 11 | 0.94255 | 0.95061 | 0.85352 | 0.35637 |
| wiki | TGN | 29 | 0.95882 | 0.96168 | 0.87891 | 0.18386 |
| wiki | TGN | 47 | 0.96246 | 0.96736 | 0.87891 | 0.1345 |

All eight snapshots exceeded the registered AUROC/AP floor of 0.55 and had measurable historical-input contrast. These metrics qualify predictors; they do not rank explanations.

## Functional input sensitivity

Exact singleton replacement against the fitting mean, averaged within the largest candidate pool. Thresholds are absolute logit units and used for description only. Every locked link remains enrolled.

| dataset | model | d | mean_abs | max_abs | fraction_above_0p00001 | fraction_above_0p001 |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | TGAT | 1152 | 0.0041735 | 0.15658 | 0.97298 | 0.5608 |
| reddit | TGN | 1152 | 0.0016556 | 0.07153 | 0.94708 | 0.34382 |
| uci | TGAT | 96 | 0.016279 | 0.21928 | 0.9401 | 0.62934 |
| uci | TGN | 96 | 0.015451 | 0.13057 | 0.94488 | 0.6862 |
| wiki | TGAT | 1152 | 0.0032236 | 0.23067 | 0.85229 | 0.37044 |
| wiki | TGN | 1152 | 0.0013954 | 0.109 | 0.81743 | 0.2051 |
