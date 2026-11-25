# Targeted repair of donor mismatch

The incumbent’s held-out error exceeded its panel error by 0.04456 logits averaged across datasets. The revision initialized from RMS signed feature effects across the fitting bank and then optimized on just the common panel. It improved Wikipedia panel retention substantially but worsened unseen performance by more than 0.002 on both datasets. The original bank start advanced to pruning. A second revision had no newly established failure mechanism.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.005176 | 0.0694073 | -0.0891896 | 26 | 2.66667 | 0.0430186 |
| reddit | P3 | 0.0787745 | 0.118119 | -0.00906516 | 40 | 1 | 0.0485393 |
| reddit | base | 0.00611035 | 0.0697554 | -0.0875384 | 22 | 1 | 0.0361208 |
| reddit | repair | 0.00612075 | 0.073682 | -0.0894296 | 22 | 1 | 0.0343163 |
| wiki | P2 | 0.00216593 | 0.0322251 | -0.0264462 | 24 | 2.33333 | 0.155931 |
| wiki | P3 | 0.0314202 | 0.0571087 | 0.00659409 | 40 | 1 | 0.182365 |
| wiki | base | 0.00657437 | 0.032057 | -0.0348035 | 22 | 1 | 0.142197 |
| wiki | repair | 0.00249359 | 0.0352332 | -0.0302259 | 21.75 | 1 | 0.13627 |

[locks/refine.json](locks/refine.json) · [locks/prune.json](locks/prune.json)
