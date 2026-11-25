# Confirmation design and its limits

The locked algorithm was served to 12 later chronologically distinct Wikipedia target links across all three checkpoints, and eight later Reddit links on a second architecture. Each target supplied 64 original historical feature addresses and four feature budgets. The 144 Wikipedia target/seed/budget combinations and 32 Reddit combinations have effective target counts of 12 and 8. The structural selection excludes earlier target links and keeps actual native routes. The same graph history may contribute to many targets.

| split | seed | worst | unseen | absolute | seconds |
|---|---|---|---|---|---|
| reddit | 0 | 0.00979585 | 0.0456661 | 0.0352631 | 0.0303058 |
| test | 11 | 0.00140565 | 0.000162059 | 0.0177381 | 0.0601154 |
| test | 29 | 0.000688067 | 0.000206631 | 0.0140884 | 0.0435679 |
| test | 47 | 0.000715232 | 0.000521049 | 0.0135961 | 0.0418156 |

The main bootstrap resampled whole target links 10,000 times per comparison. As a sensitivity check, six adjacent Wikipedia target pairs and four adjacent Reddit pairs were used as coarser clusters. The paired 95% intervals for the gain over the greedy portfolio were [0.000165, 0.001431] and [0.00460, 0.01402]. Even these blocks can share history. Confidence intervals describe this workload and give no across-graph population guarantee.

The published approximation, expensive re-gradient solver and fixed-budget gradient search have different costs. The frozen primary threshold was an absolute improvement exceeding 0.001 logits plus a positive lower paired bound against the strongest direct matched-cost competitor. Wikipedia missed the magnitude criterion against the static solver and greedy portfolio. Reddit cleared it against both, but higher-cost alternatives and an unregistered donor narrow the claim. [Registered decision](locks/problem.json) · [All comparisons](tables/paired.csv)
