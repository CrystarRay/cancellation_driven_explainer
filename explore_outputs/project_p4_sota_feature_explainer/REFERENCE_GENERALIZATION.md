# Generalization to earlier but unseen donor values

Earlier donor IDs are sampled from disjoint banks for fitting and each evaluation phase. Within every native game the withheld vectors have different eligible values from all fitting vectors and each other. Eight such values were available in every 72- and 96-coordinate game. A donor is drawn as one historical feature row and broadcast across enrolled events at their eligible cells. This defines a specific replacement distribution. It does not sample an entire alternate history.

| dataset | method | panel | unseen | tail | out_worst | out_var | ref_gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P | 0.0103913 | 0.0583146 | 0.153821 | 0.213065 | 0.0103811 | 0.0479232 |
| reddit | P2 | 0.00915227 | 0.0554622 | 0.13836 | 0.189191 | 0.00872682 | 0.04631 |
| reddit | P3 | 0.0457019 | 0.0879751 | 0.203007 | 0.257098 | 0.0139483 | 0.0422731 |
| reddit | P4 | 0.00859212 | 0.0543355 | 0.142233 | 0.197819 | 0.00905391 | 0.0457434 |
| reddit | matched | 0.00810557 | 0.0555651 | 0.143974 | 0.204426 | 0.00976282 | 0.0474595 |
| reddit | owen_panel | 0.00838484 | 0.0599481 | 0.158051 | 0.221691 | 0.0109977 | 0.0515633 |
| wiki | P | 0.00238218 | 0.0655804 | 0.235541 | 0.416556 | 0.0654196 | 0.0631982 |
| wiki | P2 | 0.0020624 | 0.0611202 | 0.219036 | 0.38262 | 0.053559 | 0.0590578 |
| wiki | P3 | 0.0209047 | 0.0836356 | 0.259463 | 0.44262 | 0.0591985 | 0.0627309 |
| wiki | P4 | 0.00218424 | 0.066992 | 0.242725 | 0.422246 | 0.0605722 | 0.0648078 |
| wiki | matched | 0.00207325 | 0.0632871 | 0.228538 | 0.400715 | 0.0586966 | 0.0612138 |
| wiki | owen_panel | 0.00167343 | 0.0663008 | 0.240972 | 0.423403 | 0.0618937 | 0.0646273 |

## Cross-cohort value exclusion

The registered unseen panel excluded all fitting-bank values for the same query. A cross-cohort release audit found that 15/96 Wikipedia and 5/96 Reddit donor vectors in the primary game repeated values previously observed on other links. With each selected mask frozen, we applied a stricter filter to the original reserved donor stream, excluding all fitting rows and fitted means across cohorts, and every previously evaluated development reference projected onto the target coordinates. Each game still had eight distinct qualifying vectors. The supplemental replay added 4,314 native verification worlds across all seeds and widths. It did not affect selection, tuning, or the registered endpoints.

With cross-cohort value exclusion, Reddit unseen means were 0.05561 for P4 and 0.06094 for panel-guided Owen. The P4 minus Owen difference was −0.00533 [−0.01046, −0.00023]. Wikipedia P4 deteriorated relative to P2 by 0.00976 [0.00055, 0.02464]. Reddit P4 minus P2 was −0.00090 [−0.00605, 0.00410]. These stricter results preserve the qualitative conclusions.

| dataset | method | unseen | tail |
| --- | --- | --- | --- |
| reddit | P2 | 0.056509 | 0.139626 |
| reddit | P3 | 0.0897124 | 0.203363 |
| reddit | P4 | 0.055609 | 0.143789 |
| reddit | matched | 0.0565629 | 0.145818 |
| reddit | owen_panel | 0.0609414 | 0.159355 |
| wiki | P2 | 0.0727056 | 0.247787 |
| wiki | P3 | 0.0968982 | 0.289135 |
| wiki | P4 | 0.0824629 | 0.281072 |
| wiki | matched | 0.0760088 | 0.258903 |
| wiki | owen_panel | 0.0805422 | 0.277727 |

| dataset | method | diff | lo | hi | blocks_lo | blocks_hi |
| --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | -0.000899979 | -0.00604848 | 0.00410202 | -0.00644099 | 0.00395168 |
| reddit | matched | -0.00095387 | -0.00615698 | 0.00345364 | -0.00576941 | 0.00365878 |
| reddit | owen_panel | -0.00533237 | -0.0104568 | -0.000228219 | -0.00813675 | -0.00264179 |
| wiki | P2 | 0.00975723 | 0.000549946 | 0.0246408 | 0.000702549 | 0.0235866 |
| wiki | matched | 0.00645411 | 0.000193195 | 0.0164365 | -4.97468e-05 | 0.0160303 |
| wiki | owen_panel | 0.00192065 | -0.00526317 | 0.00934093 | -0.00412107 | 0.00887161 |

[locks/strict_references.json](locks/strict_references.json) · [tables/cross_phase_reference_values.csv](tables/cross_phase_reference_values.csv)

| dataset | method | metric | n | diff | lo | hi | blocks_lo | blocks_hi | lower |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | matched | unseen | 12 | 0.00370491 | 0.000148055 | 0.00812334 | -0.000126138 | 0.00774287 | 0.25 |
| wiki | matched | tail | 12 | 0.0141873 | 0.000234267 | 0.0322713 | -7.78298e-05 | 0.0306225 | 0.25 |
| wiki | P2 | unseen | 12 | 0.00587178 | 0.000444778 | 0.0131567 | 0.000491283 | 0.0120653 | 0.25 |
| wiki | P2 | tail | 12 | 0.0236896 | 0.00171323 | 0.0530481 | 0.00219164 | 0.0483778 | 0.25 |
| wiki | owen_panel | unseen | 12 | 0.000691226 | -0.00536662 | 0.00609957 | -0.00424178 | 0.00549085 | 0.25 |
| wiki | owen_panel | tail | 12 | 0.00175327 | -0.0230554 | 0.0238495 | -0.0187676 | 0.0222741 | 0.25 |
| reddit | matched | unseen | 12 | -0.00122955 | -0.00643264 | 0.00328417 | -0.00627256 | 0.00357167 | 0.666667 |
| reddit | matched | tail | 12 | -0.00174025 | -0.0132917 | 0.0101648 | -0.0143132 | 0.0100615 | 0.583333 |
| reddit | P2 | unseen | 12 | -0.0011267 | -0.00633924 | 0.00396066 | -0.00688009 | 0.00382883 | 0.5 |
| reddit | P2 | tail | 12 | 0.00387305 | -0.0107688 | 0.0195077 | -0.0113782 | 0.0188968 | 0.5 |
| reddit | owen_panel | unseen | 12 | -0.00561257 | -0.0106732 | -0.000503746 | -0.00811869 | -0.0031917 | 0.666667 |
| reddit | owen_panel | tail | 12 | -0.0158174 | -0.0315062 | 0.00028614 | -0.0271841 | -0.00531545 | 0.75 |

The Reddit unseen advantage over panel-guided Owen was 0.00561 logits, while the upper confidence bound for P4 panel deterioration was 0.00244. Wikipedia unseen performance worsened versus P2 by 0.00587. Two-link block intervals in the table show sensitivity to shared histories. Reference variance is the mean within-case population variance across withheld values.

[REFERENCE_MANIFEST.json](REFERENCE_MANIFEST.json)

[figures/07_references.png](figures/07_references.png) · [figures/18_transfer.png](figures/18_transfer.png)
