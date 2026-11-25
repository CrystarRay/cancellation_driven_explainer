# A · Building the first sparse retained set

Magnitude and signed balancing shared the factual full gradient. The native-target variant measures the empty keep logits. The constructive variant adds coordinates to reduce the predicted residual. The two empty-state variants calculate one or three reference-specific raw derivatives at the opposite end of the retention path. The three-reference version led the large-width development comparison. Its gradient is available together with the exact reference logit in one batched differentiated call.

| dataset | method | initial | panel | worst | unseen | tail | suppression | absolute | worlds | back | grad_rows | selection_s | end_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reddit | A_construct | 0.12392 | 0.081159 | 0.17901 | 0.50036 | 1.1602 | 0.087162 | 0.17799 | 19 | 1 | 1 | 0.049031 | 0.17035 |
| reddit | A_empty_mean | 0.11362 | 0.068643 | 0.14002 | 0.4572 | 1.0582 | 0.072692 | 0.18794 | 18 | 1 | 1 | 0.06068 | 0.182 |
| reddit | A_empty_panel | 0.10428 | 0.05314 | 0.11828 | 0.44677 | 1.0323 | 0.052539 | 0.16807 | 18 | 1 | 3 | 0.056855 | 0.17818 |
| reddit | A_magnitude | 0.24195 | 0.14519 | 0.33473 | 0.46197 | 1.0691 | 0.032619 | 0.14207 | 16 | 1 | 1 | 0.047576 | 0.1689 |
| reddit | A_signed | 0.16843 | 0.095772 | 0.19828 | 0.45772 | 1.0491 | 0.021412 | 0.1904 | 19 | 1 | 1 | 0.05889 | 0.18021 |
| reddit | A_target | 0.13235 | 0.082012 | 0.16343 | 0.46892 | 1.0901 | 0.076381 | 0.18777 | 19 | 1 | 1 | 0.062032 | 0.18335 |
| reddit | P2 | 0.13235 | 0.071656 | 0.15003 | 0.46427 | 1.0658 | 0.064054 | 0.1965 | 26.312 | 2.4375 | 5.3125 | 0.093642 | 0.21496 |
| reddit | P4 | 0.20098 | 0.12225 | 0.25774 | 0.48456 | 1.0974 | 0.033754 | 0.15927 | 19 | 1 | 1 | 0.083517 | 0.20484 |
| wiki | A_construct | 0.0826 | 0.05852 | 0.098044 | 0.23692 | 0.5028 | 0.083824 | 0.20316 | 19 | 1 | 1 | 0.16035 | 1.5934 |
| wiki | A_empty_mean | 0.060418 | 0.04349 | 0.086772 | 0.21994 | 0.46245 | 0.083774 | 0.19407 | 18 | 1 | 1 | 0.16302 | 1.5961 |
| wiki | A_empty_panel | 0.048833 | 0.029583 | 0.05412 | 0.22884 | 0.47691 | 0.070845 | 0.17917 | 18 | 1 | 3 | 0.15665 | 1.5897 |
| wiki | A_magnitude | 0.10083 | 0.053076 | 0.10589 | 0.22229 | 0.46793 | 0.096797 | 0.19995 | 16 | 1 | 1 | 0.14342 | 1.5765 |
| wiki | A_signed | 0.079384 | 0.048368 | 0.096321 | 0.22373 | 0.47707 | 0.10213 | 0.20351 | 19 | 1 | 1 | 0.16415 | 1.5972 |
| wiki | A_target | 0.068161 | 0.048559 | 0.093142 | 0.2229 | 0.4631 | 0.10281 | 0.21325 | 19 | 1 | 1 | 0.17309 | 1.6061 |
| wiki | P2 | 0.068161 | 0.032864 | 0.059353 | 0.22068 | 0.46237 | 0.099398 | 0.22034 | 25.562 | 2.3125 | 4.9375 | 0.25694 | 1.69 |
| wiki | P4 | 0.092166 | 0.054343 | 0.10589 | 0.21681 | 0.45236 | 0.093001 | 0.19541 | 19 | 1 | 1 | 0.17973 | 1.6128 |

| dataset | query | d | k | method | acquisition | initial | search_worlds | panel |
|---|---|---|---|---|---|---|---|---|
| wiki | 126428 | 72 | 8 | owen | 1160 | 0.00097501 | 22 | 0.00013226 |
| wiki | 126428 | 72 | 8 | gradient | 1 | 0.0012665 | 22 | 6.7225e-05 |
| wiki | 126428 | 72 | 32 | owen | 1160 | 9.4235e-05 | 22 | 4.1431e-07 |
| wiki | 126428 | 72 | 32 | gradient | 1 | 0.00024412 | 22 | 9.7028e-06 |
| reddit | 507338 | 72 | 8 | owen | 1160 | 0.019352 | 22 | 0.0041095 |
| reddit | 507338 | 72 | 8 | gradient | 1 | 0.019352 | 22 | 0.0041095 |
| reddit | 507338 | 72 | 32 | owen | 1160 | 0.0046575 | 22 | 0.00067194 |
| reddit | 507338 | 72 | 32 | gradient | 1 | 0.0042423 | 22 | 0.0007081 |

Owen initialization used the pinned author solver on a 72-cell development game per dataset and a common search wrapper. Acquisition is charged separately. [Figure 4](figures/04.png)

Full development results include widths 288, 576 and 1,152. This table pools the two large widths and k=8/32 on four development links per dataset. [Raw cases](tables/dev.csv)
