# Confirmation after source and method freeze

| dataset | method | metric | n | cases | p6 | baseline | diff | lo | hi | block_lo | block_hi | lower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | IG3_exchange | panel | 16 | 128 | 0.26152 | 0.39988 | -0.13835 | -0.20013 | -0.089098 | -0.19137 | -0.091284 | 0.9375 |
| reddit | IG3_exchange | unseen | 16 | 128 | 0.65054 | 0.62591 | 0.024625 | 0.000658 | 0.048197 | 0.0048614 | 0.044388 | 0.3125 |
| reddit | IG3_exchange | suppression | 16 | 128 | 0.30015 | 0.25617 | 0.043988 | -0.035214 | 0.15164 | -0.068005 | 0.16349 | 0.4375 |
| reddit | IG3_exchange | end_s | 16 | 128 | 0.14569 | 0.14034 | 0.0053575 | 0.0023303 | 0.0083648 | 0.0036896 | 0.0064548 | 0.0625 |
| reddit | P2 | panel | 16 | 128 | 0.26152 | 0.33532 | -0.073794 | -0.13132 | -0.033623 | -0.11831 | -0.037506 | 0.9375 |
| reddit | P2 | unseen | 16 | 128 | 0.65054 | 0.61054 | 0.039997 | 0.0095667 | 0.069813 | 0.0087462 | 0.071247 | 0.3125 |
| reddit | P2 | suppression | 16 | 128 | 0.30015 | 0.39462 | -0.094471 | -0.15533 | -0.033489 | -0.1508 | -0.038143 | 0.75 |
| reddit | P2 | end_s | 16 | 128 | 0.14569 | 0.15761 | -0.011915 | -0.016244 | -0.0074114 | -0.014195 | -0.0096354 | 0.875 |
| reddit | P4 | panel | 16 | 128 | 0.26152 | 0.42615 | -0.16463 | -0.2241 | -0.1135 | -0.22204 | -0.11127 | 0.9375 |
| reddit | P4 | unseen | 16 | 128 | 0.65054 | 0.62213 | 0.028408 | -0.010016 | 0.070674 | -0.00049044 | 0.057306 | 0.3125 |
| reddit | P4 | suppression | 16 | 128 | 0.30015 | 0.19472 | 0.10543 | 0.023474 | 0.2086 | -0.0039618 | 0.2066 | 0.25 |
| reddit | P4 | end_s | 16 | 128 | 0.14569 | 0.15678 | -0.011087 | -0.016657 | -0.0070201 | -0.015273 | -0.0075634 | 0.9375 |
| reddit | ordinary | panel | 16 | 128 | 0.26152 | 0.4178 | -0.15628 | -0.22742 | -0.10001 | -0.22699 | -0.093304 | 1 |
| reddit | ordinary | unseen | 16 | 128 | 0.65054 | 0.63576 | 0.014774 | -0.019182 | 0.050724 | -0.015729 | 0.045277 | 0.4375 |
| reddit | ordinary | suppression | 16 | 128 | 0.30015 | 0.20089 | 0.099263 | 0.017906 | 0.20542 | -0.0064048 | 0.21445 | 0.3125 |
| reddit | ordinary | end_s | 16 | 128 | 0.14569 | 0.13723 | 0.0084668 | 0.0050512 | 0.012366 | 0.0048816 | 0.011042 | 0 |
| wiki | IG3_exchange | panel | 16 | 384 | 0.02694 | 0.029965 | -0.0030248 | -0.0052848 | -0.0010837 | -0.0050247 | -0.001025 | 0.8125 |
| wiki | IG3_exchange | unseen | 16 | 384 | 0.21403 | 0.21161 | 0.0024156 | -0.0010516 | 0.006766 | -0.00036518 | 0.0058466 | 0.4375 |
| wiki | IG3_exchange | suppression | 16 | 384 | 0.039606 | 0.039108 | 0.00049825 | -0.0035806 | 0.0050745 | -0.002931 | 0.0031989 | 0.5 |
| wiki | IG3_exchange | end_s | 16 | 384 | 1.1423 | 1.1391 | 0.0031906 | -0.01656 | 0.021137 | -0.019262 | 0.025643 | 0.25 |
| wiki | P2 | panel | 16 | 384 | 0.02694 | 0.028971 | -0.0020311 | -0.003193 | -0.0010095 | -0.0025464 | -0.0014883 | 0.8125 |
| wiki | P2 | unseen | 16 | 384 | 0.21403 | 0.21441 | -0.00037978 | -0.0043379 | 0.0031662 | -0.0028217 | 0.0020622 | 0.6875 |
| wiki | P2 | suppression | 16 | 384 | 0.039606 | 0.038079 | 0.0015271 | -0.0018768 | 0.005155 | -0.0024453 | 0.0054996 | 0.5 |
| wiki | P2 | end_s | 16 | 384 | 1.1423 | 1.3288 | -0.18651 | -0.25413 | -0.12875 | -0.24652 | -0.14874 | 1 |
| wiki | P4 | panel | 16 | 384 | 0.02694 | 0.040759 | -0.013819 | -0.029722 | -0.0042808 | -0.028131 | -0.0044946 | 0.9375 |
| wiki | P4 | unseen | 16 | 384 | 0.21403 | 0.20542 | 0.0086113 | 0.00010989 | 0.016433 | -0.0010736 | 0.020549 | 0.125 |
| wiki | P4 | suppression | 16 | 384 | 0.039606 | 0.045163 | -0.0055575 | -0.02181 | 0.0047342 | -0.017587 | 0.0030584 | 0.3125 |
| wiki | P4 | end_s | 16 | 384 | 1.1423 | 1.1197 | 0.022646 | 0.0047343 | 0.040498 | 0.0017375 | 0.050564 | 0.25 |
| wiki | ordinary | panel | 16 | 384 | 0.02694 | 0.030917 | -0.0039766 | -0.0061168 | -0.0020237 | -0.0061376 | -0.0018157 | 0.8125 |
| wiki | ordinary | unseen | 16 | 384 | 0.21403 | 0.21347 | 0.00055379 | -0.0023402 | 0.004262 | -0.001826 | 0.0043547 | 0.5 |
| wiki | ordinary | suppression | 16 | 384 | 0.039606 | 0.038914 | 0.00069206 | -0.003551 | 0.0047101 | -0.0034454 | 0.0048295 | 0.375 |
| wiki | ordinary | end_s | 16 | 384 | 1.1423 | 1.1022 | 0.040077 | 0.023068 | 0.057819 | 0.01893 | 0.065251 | 0.0625 |

Differences are P6 minus the comparator. Each analysis averages correlated seeds, feature budgets and candidate widths within the same link. The interval resamples sixteen links 12,000 times per dataset. Block intervals group four adjacent links. Shared prefixes and four temporal blocks restrict population inference. The preregistered pooled panel improvement passed the 0.001-logit absolute margin and directional interval against ordinary and P2 on both datasets. Dataset and architecture change together. Secondary and individual-width contrasts are descriptive.

| dataset | comparison | method | diff | lo | hi | block_lo | block_hi |
|---|---|---|---|---|---|---|---|
| reddit | 576 | IG3_exchange | -0.077323 | -0.1407 | -0.037557 | -0.1456 | -0.033759 |
| reddit | 1152 | IG3_exchange | -0.19938 | -0.26834 | -0.13508 | -0.25373 | -0.14504 |
| reddit | 576 | P2 | -0.033325 | -0.088798 | -0.00066698 | -0.083994 | -0.0024755 |
| reddit | 1152 | P2 | -0.11426 | -0.17893 | -0.057516 | -0.15722 | -0.066456 |
| reddit | 576 | ordinary | -0.075816 | -0.14435 | -0.030998 | -0.15427 | -0.021668 |
| reddit | 1152 | ordinary | -0.23674 | -0.3161 | -0.16407 | -0.31414 | -0.15933 |
| wiki | 576 | IG3_exchange | -0.00096432 | -0.002477 | 0.00027882 | -0.0014354 | -0.00028662 |
| wiki | 1152 | IG3_exchange | -0.0050853 | -0.0085313 | -0.0020159 | -0.008614 | -0.0015566 |
| wiki | 576 | P2 | -0.00056196 | -0.0019849 | 0.00079842 | -0.0013638 | 0.00012048 |
| wiki | 1152 | P2 | -0.0035003 | -0.0050391 | -0.0021256 | -0.0045394 | -0.0024613 |
| wiki | 576 | ordinary | -0.001531 | -0.0028837 | -0.00033542 | -0.0024707 | -0.00041185 |
| wiki | 1152 | ordinary | -0.0064223 | -0.0098939 | -0.0032731 | -0.0099804 | -0.0028642 |

Same-resource results use identical candidate pools, outputs and verification references. P2 typically spends more worlds and derivative rows. Ordinary typically spends one fewer differentiated batch row pair than P6 (one differentiated row versus three). IG3_exchange exactly matches P6 on all three native resource counts. A same-time advantage over ordinary is unestablished. [Preregistration](PROTOCOL.md) · [Freeze hashes](locks/freeze.json) · [Per-link and per-seed cases](tables/test.csv)
