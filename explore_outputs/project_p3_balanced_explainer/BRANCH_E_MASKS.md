# E · Differentiable historical masks

Two projected-gradient steps optimize the soft keep loss and active removal shortfall on original input values under two references. Projection enforces the capped simplex with sum k. Top-k rounding enforces discrete cardinality. A hybrid follows rounding with native exchange. The following table evaluates rounding on the same two optimized references and shows feature-set overlap across two initial seeds.

| dataset | continuous | rounded | seed_jaccard | saturation |
|---|---|---|---|---|
| reddit | 0.048356 | 0.064468 | 0.53077 | 0.033333 |
| wiki | 0.053174 | 0.051363 | 0.30385 | 0.025694 |

| dataset | method | in_mean | out_mean | out_tail | suppression | attain | worlds |
|---|---|---|---|---|---|---|---|
| reddit | A_soft | 0.072439 | 0.097872 | 0.21535 | 0.023333 | 0.5625 | 40 |
| reddit | E_hybrid | 0.10278 | 0.11568 | 0.23019 | 0.049142 | 0.75 | 40 |
| reddit | E_mask | 0.1166 | 0.1189 | 0.21864 | 0.0030874 | 0.25 | 28 |
| reddit | E_seed2 | 0.11585 | 0.13738 | 0.28859 | 0.01383 | 0.375 | 28 |
| wiki | A_soft | 0.01867 | 0.045343 | 0.12315 | 0.099847 | 0.3125 | 39.25 |
| wiki | E_hybrid | 0.044026 | 0.064092 | 0.15113 | 0.13904 | 0.5 | 40 |
| wiki | E_mask | 0.049171 | 0.071079 | 0.15437 | 0.10479 | 0.3125 | 28 |
| wiki | E_seed2 | 0.050171 | 0.074238 | 0.16307 | 0.1141 | 0.3125 | 28 |

Rounding increased average error on Reddit and slightly decreased it on Wikipedia. Its discrete result and initialization variability did not justify including the optimizer. [Per-query diagnostics](tables/mask_diagnostics.csv)
