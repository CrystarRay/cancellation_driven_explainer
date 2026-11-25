# Independent chronological benchmark

Confirmation enrolled 24 earlier-unseen target links in each dataset. Three Wikipedia checkpoints and one Reddit checkpoint, five widths and four fixed budgets produce 1,920 P4 selections. Core comparators use all the same cases; high-cost competitors use two prespecified targets per dataset (target links are distinct and may share individual nodes). All eight withheld vectors were checked against projected fitting/development values. Native state and neighbor retrieval preserve real history. The final targets share large factual prefixes, so the independent unit used in inference is the link with an additional four-link block sensitivity.

| dataset | method | metric | n | matched_cases | p4 | other | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | panel | 24 | 192 | 0.31957 | 0.23075 | 0.08882 | 0.059406 | 0.1231 | 0.06006 | 0.11837 | 0 |
| reddit | P2 | unseen | 24 | 192 | 0.67194 | 0.64487 | 0.027066 | 0.010985 | 0.046984 | 0.0080834 | 0.050166 | 0.16667 |
| reddit | P2 | tail | 24 | 192 | 1.4393 | 1.3943 | 0.045002 | 0.018436 | 0.072396 | 0.014183 | 0.073728 | 0.29167 |
| reddit | P2 | suppression | 24 | 192 | 0.11025 | 0.23356 | -0.12331 | -0.18067 | -0.072072 | -0.18793 | -0.070063 | 0.79167 |
| reddit | P2 | worlds | 24 | 192 | 19 | 26.078 | -7.0781 | -7.7344 | -6.375 | -7.5156 | -6.5156 | 1 |
| reddit | P2 | back | 24 | 192 | 1 | 2.3594 | -1.3594 | -1.5781 | -1.125 | -1.5052 | -1.1719 | 1 |
| reddit | P2 | warm_s | 24 | 192 | 0.1077 | 0.11071 | -0.0030033 | -0.0092169 | 0.0030354 | -0.010275 | 0.0031761 | 0.625 |
| reddit | P2 | end_s | 24 | 192 | 0.19262 | 0.19563 | -0.0030033 | -0.0092169 | 0.0030354 | -0.010275 | 0.0031761 | 0.625 |
| wiki | P2 | panel | 24 | 576 | 0.049282 | 0.03976 | 0.0095219 | 0.0047174 | 0.014771 | 0.0043164 | 0.016358 | 0.083333 |
| wiki | P2 | unseen | 24 | 576 | 0.2416 | 0.2461 | -0.0044993 | -0.010916 | 0.0030342 | -0.0093364 | 0.0016984 | 0.66667 |
| wiki | P2 | tail | 24 | 576 | 0.61409 | 0.61821 | -0.0041203 | -0.024118 | 0.020737 | -0.021178 | 0.014617 | 0.70833 |
| wiki | P2 | suppression | 24 | 576 | -0.0013006 | -0.0042566 | 0.002956 | -0.0026271 | 0.0096105 | -0.0010973 | 0.0087816 | 0.54167 |
| wiki | P2 | worlds | 24 | 576 | 18.969 | 26.01 | -7.0417 | -7.4375 | -6.6406 | -7.2448 | -6.9167 | 1 |
| wiki | P2 | back | 24 | 576 | 1 | 2.3542 | -1.3542 | -1.4861 | -1.2188 | -1.434 | -1.3003 | 1 |
| wiki | P2 | warm_s | 24 | 576 | 0.52849 | 0.7771 | -0.2486 | -0.30538 | -0.19395 | -0.30737 | -0.19618 | 1 |
| wiki | P2 | end_s | 24 | 576 | 1.0999 | 1.3485 | -0.2486 | -0.30538 | -0.19395 | -0.30737 | -0.19618 | 1 |

Positive differences on panel/unseen favor P2. The intervals use 12,000 bootstrap replicates. “lower” is the fraction of links with strictly lower P4 performance on that numerical metric. Descriptive comparisons have no multiplicity correction. The primary 0.001-logit improvement was unsupported on either dataset. The 20% preparation-inclusive efficiency criterion also failed, and the quality-preservation intervals were insufficient.

| dataset | metric | diff | lo | hi | block_lo | block_hi |
|---|---|---|---|---|---|---|
| reddit | panel | 0.036456 | 0.020181 | 0.055241 | 0.02428 | 0.048248 |
| reddit | unseen | 0.012562 | -0.00049565 | 0.028895 | -0.00024912 | 0.029734 |
| reddit | end_s | 0.023449 | 0.017243 | 0.030913 | 0.017487 | 0.033817 |
| wiki | panel | 0.0078585 | 0.0042955 | 0.01233 | 0.0037317 | 0.014044 |
| wiki | unseen | -0.0034901 | -0.012359 | 0.008707 | -0.010765 | 0.0073727 |
| wiki | end_s | 0.032848 | -0.018168 | 0.084073 | -0.0076811 | 0.073377 |

| dataset | method | metric | n | matched_cases | p4 | other | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | P2 | panel | 24 | 152 | 0.34075 | 0.24217 | 0.099134 | 0.064225 | 0.13743 | 0.061846 | 0.13938 | 0.041667 |
| wiki | P2 | panel | 21 | 348 | 0.050678 | 0.041528 | 0.0098171 | 0.0046152 | 0.015161 | 0.006323 | 0.013061 | 0.047619 |

Strong-signal subgroup above uses confirmation cases where at least two of four independently sampled cells in the added increment produced material effects. It is a descriptive subgroup with noisy membership. The preparation-inclusive P4 comparison on two fresh cost-panel links is a smaller study. No P4 algorithm choice was made on either dataset. [Per-seed results](tables/per_seed.csv) · [Paired comparisons](tables/paired.csv) · [Within-width actual-resource matches](tables/same_cost.csv)

[Figure 12](figures/12_p4_p2.png) · [Figure 17](figures/17_seeds.png)
