# B · Generalization across replacement patterns

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | seconds |
|---|---|---|---|---|---|---|
| B_average | reddit | 0.0464395 | 0.0142352 | 0.65 | 22 | 0.0322418 |
| B_average | wiki | 0.0157201 | 0.0054728 | 0.7 | 22 | 0.0998216 |
| B_challenger | reddit | 0.0482731 | 0.013384 | 0.7 | 22 | 0.0280681 |
| B_challenger | wiki | 0.0159559 | 0.0052432 | 0.75 | 22 | 0.0897413 |
| B_conditional | reddit | 0.0516265 | 0.152948 | 0.65 | 22 | 0.0327894 |
| B_conditional | wiki | 0.0156785 | 0.0565447 | 0.8 | 22 | 0.0999045 |
| B_diverse | reddit | 0.049347 | 0.0531398 | 0.8 | 22 | 0.0307943 |
| B_diverse | wiki | 0.0195418 | 0.0162284 | 0.8 | 22 | 0.0979552 |
| B_hard | reddit | 0.0510693 | 0.0451874 | 0.7 | 22 | 0.0322802 |
| B_hard | wiki | 0.0159244 | 0.0149002 | 0.8 | 22 | 0.0984973 |
| B_mean | reddit | 0.0461151 | 0.0961407 | 0.7 | 8 | 0.0226468 |
| B_mean | wiki | 0.0158075 | 0.034339 | 0.8 | 8 | 0.0617413 |
| B_proxy | reddit | 0.0407551 | 0.0325277 | 0.7 | 22 | 0.0347623 |
| B_proxy | wiki | 0.0177718 | 0.0114362 | 0.7 | 22 | 0.100051 |
| B_random5 | reddit | 0.0464398 | 0.0187518 | 0.7 | 36 | 0.0404927 |
| B_random5 | wiki | 0.0173973 | 0.00838613 | 0.7 | 36 | 0.135317 |
| project_p | reddit | 0.0497187 | 0.0134551 | 0.7 | 22 | 0.0273514 |
| project_p | wiki | 0.0167914 | 0.00523557 | 0.75 | 22 | 0.0939333 |

All comparisons were evaluated against the same three registered in-panel references, including methods optimized on a different subset. B_average accepts candidates by mean panel discrepancy. B_mean uses only the fitting mean. B_conditional chooses empirical donors close to the event rows on ineligible raw coordinates. B_diverse uses farthest-first coverage. B_hard screens donors using absolute predicted all-replaced contrast. B_random5 evaluates two additional random empirical references. B_proxy uses a tail linear sensitivity estimate over 25 fitting vectors for proposal screening. Proxy optimization improved Reddit unseen error but had excessive common-panel error. B_challenger limited the proxy to the second near-tied proposal. The less complex B_average won the registered tournament.

Separate tradeoffs are visible in the table. Optimizing on one reference was cheap but damaged the common-panel result. Draws are value-disjoint on each query, with a changed empirical distribution arising from deduplication. The common-panel score does not certify performance for arbitrary histories or donor distributions.
