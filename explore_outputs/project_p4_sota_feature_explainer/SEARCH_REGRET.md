# Search regret against native enumeration

Absolute regret subtracts the exact three-reference minimum at the same cardinality. Gap closure uses the median uniformly selected fixed-size mask as the starting point. Relative regret and closure are omitted when their denominators are below precision thresholds. Repeated masks, references, seeds and budgets within one link are dependent measurements.

| dataset | method | regret | worlds | backwards |
| --- | --- | --- | --- | --- |
| reddit | P | 0.0133478 | 22 | 1 |
| reddit | P2 | 0 | 26.5 | 2.5 |
| reddit | P3 | 0.0639087 | 40 | 1 |
| reddit | P4 | 0 | 19 | 1 |
| reddit | ablation | 0.0290694 | 8 | 0 |
| reddit | backward | 0.0214049 | 69.75 | 0 |
| reddit | gradient | 0.0461152 | 1 | 1 |
| reddit | greedy | 0.00469397 | 45 | 0 |
| reddit | ig | 0.0290694 | 16 | 4 |
| reddit | kernel | 0.0290694 | 162 | 0 |
| reddit | mask | 0.020808 | 28 | 4 |
| reddit | matched | 0 | 19 | 1 |
| reddit | midpoint | 0.0290694 | 1 | 1 |
| reddit | owen | 0.0290694 | 64 | 0 |
| reddit | owen_panel | 0 | 120.25 | 0 |
| reddit | refresh | 0.00173575 | 28 | 3 |
| reddit | runner_up | 0.000797351 | 20.5 | 1 |
| reddit | unpruned | 0 | 22 | 1 |
| reddit | wrap_ablation | 0.000797351 | 29.25 | 1 |
| reddit | wrap_gradient | 0.000797351 | 20.5 | 1 |
| reddit | wrap_ig | 0.000797351 | 37.25 | 5 |
| reddit | wrap_kernel | 0.000797351 | 183.25 | 1 |
| reddit | wrap_midpoint | 0.000797351 | 22.25 | 2 |
| reddit | wrap_owen | 0.000797351 | 85.25 | 1 |
| wiki | P | 0.000153472 | 22 | 1 |
| wiki | P2 | 0.000167649 | 19 | 1.5 |
| wiki | P3 | 0.00103615 | 39 | 1 |
| wiki | P4 | 0.000149972 | 17.5 | 1 |
| wiki | ablation | 0.000813557 | 8 | 0 |
| wiki | backward | 0.000101464 | 51.75 | 0 |
| wiki | gradient | 0.0009436 | 1 | 1 |
| wiki | greedy | 0 | 30.5 | 0 |
| wiki | ig | 0.000813228 | 16 | 4 |
| wiki | kernel | 0.00040052 | 162 | 0 |
| wiki | mask | 0.0010344 | 28 | 4 |
| wiki | matched | 3.26062e-05 | 17.75 | 1 |
| wiki | midpoint | 0.000813228 | 1 | 1 |
| wiki | owen | 0.000400191 | 64 | 0 |
| wiki | owen_panel | 3.26062e-05 | 89 | 0 |
| wiki | refresh | 0.000180826 | 28 | 3 |
| wiki | runner_up | 0.000149972 | 20.5 | 1 |
| wiki | unpruned | 0.000149972 | 20.5 | 1 |
| wiki | wrap_ablation | 0.000149972 | 28.5 | 1 |
| wiki | wrap_gradient | 0.000149972 | 20.5 | 1 |
| wiki | wrap_ig | 0.000149972 | 36.5 | 5 |
| wiki | wrap_kernel | 0.000149972 | 182.25 | 1 |
| wiki | wrap_midpoint | 0.000149972 | 21.5 | 2 |
| wiki | wrap_owen | 0.000149972 | 84.25 | 1 |

| phase | nonglobal | one_swap_traps | two_swap_escape |
| --- | --- | --- | --- |
| dev | 384 | 1 | 1 |
| exact_initial | 740 | 1 | 1 |
| select | 384 | 1 | 1 |
| test | 768 | 2 | 2 |

Both confirmation one-swap traps had an improving double swap. A trap exists even when a practical solver never visits it. Finite search also misses profitable single swaps because it tests only a small shortlist. [Query-paired regret uncertainty](tables/exact_pairs.csv) · [Individual methods and denominators](tables/observations.csv)
