# B · Measured intercepts and local slopes

Measured intercepts track each panel residual separately. The secant fits a bounded scalar gain per reference on the previous batch with shrinkage toward one. Ridge fits changes in the span of already measured mask differences. A current-mask refresh computes a new gradient for each panel history. The secant reduced held-out proposal MAE but did not match the gain from reference-local initialization or justify an extra fitted component.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | A_signed | 0.16843 | 0.095772 | 0.19828 | 0.45772 | 1.0491 | 0.021412 | 0.1904 | 19 | 1 | 1 | 0.05889 | 0.18021 |
| reddit | B_current | 0.16843 | 0.082028 | 0.17976 | 0.45284 | 1.0482 | 0.013797 | 0.171 | 22 | 2 | 4 | 0.064626 | 0.18595 |
| reddit | B_ridge | 0.16843 | 0.093347 | 0.19739 | 0.45692 | 1.0463 | 0.020214 | 0.1892 | 19 | 1 | 1 | 0.051516 | 0.17284 |
| reddit | B_secant | 0.16843 | 0.10442 | 0.21624 | 0.45523 | 1.0442 | 0.01366 | 0.17974 | 19 | 1 | 1 | 0.052434 | 0.17376 |
| reddit | B_static | 0.16843 | 0.14736 | 0.30861 | 0.47548 | 1.0928 | -0.051197 | 0.19368 | 19 | 1 | 1 | 0.051828 | 0.17315 |
| reddit | P2 | 0.13235 | 0.071656 | 0.15003 | 0.46427 | 1.0658 | 0.064054 | 0.1965 | 26.312 | 2.4375 | 5.3125 | 0.093642 | 0.21496 |
| wiki | A_signed | 0.079384 | 0.048368 | 0.096321 | 0.22373 | 0.47707 | 0.10213 | 0.20351 | 19 | 1 | 1 | 0.16415 | 1.5972 |
| wiki | B_current | 0.079384 | 0.037715 | 0.073895 | 0.2179 | 0.45779 | 0.089221 | 0.19341 | 22 | 2 | 4 | 0.20322 | 1.6363 |
| wiki | B_ridge | 0.079384 | 0.047277 | 0.086296 | 0.21866 | 0.46572 | 0.10475 | 0.21321 | 19 | 1 | 1 | 0.14804 | 1.5811 |
| wiki | B_secant | 0.079384 | 0.046945 | 0.096774 | 0.22134 | 0.47042 | 0.10133 | 0.21233 | 19 | 1 | 1 | 0.14748 | 1.5805 |
| wiki | B_static | 0.079384 | 0.066429 | 0.13818 | 0.21535 | 0.45526 | 0.034959 | 0.16817 | 19 | 1 | 1 | 0.14947 | 1.5825 |
| wiki | P2 | 0.068161 | 0.032864 | 0.059353 | 0.22068 | 0.46237 | 0.099398 | 0.22034 | 25.562 | 2.3125 | 4.9375 | 0.25694 | 1.69 |

| dataset | method | mae | bias | sign | rank | top1 | top_gain | best_observed | current_grad_s |
|---|---|---|---|---|---|---|---|---|---|
| reddit | current | 0.0073279 | 0.0038611 | 0.98177 | 0.90203 | 0.875 | 0.070546 | 0.20172 | 0.015964 |
| reddit | factual_static | 0.025489 | 0.0068639 | 0.92448 | 0.73635 | 0.625 | 0.056752 | 0.20172 | 0.015964 |
| reddit | residual | 0.025489 | 0.0068639 | 0.92448 | 0.75953 | 0.5 | 0.051223 | 0.20172 | 0.015964 |
| reddit | ridge | 0.016755 | 0.0031478 | 0.89714 | 0.87651 | 0.625 | 0.067576 | 0.20172 | 0.015964 |
| reddit | secant | 0.018328 | 0.0036588 | 0.90885 | 0.76741 | 0.5 | 0.059714 | 0.20172 | 0.015964 |
| wiki | current | 0.0039605 | 0.0032424 | 0.98307 | 0.97415 | 0.625 | 0.03714 | 0.078549 | 0.050509 |
| wiki | factual_static | 0.012178 | 0.0063695 | 0.98047 | 0.85376 | 0.125 | 0.029574 | 0.078549 | 0.050509 |
| wiki | residual | 0.012178 | 0.0063695 | 0.98047 | 0.94747 | 0.125 | 0.030841 | 0.078549 | 0.050509 |
| wiki | ridge | 0.0073315 | 0.001209 | 0.92448 | 0.95829 | 0.25 | 0.031161 | 0.078549 | 0.050509 |
| wiki | secant | 0.0058565 | 0.0017701 | 0.98047 | 0.92429 | 0.125 | 0.031117 | 0.078549 | 0.050509 |

Full development results include widths 288, 576 and 1,152. This table pools the two large widths and k=8/32 on four development links per dataset. [Raw cases](tables/dev.csv)
