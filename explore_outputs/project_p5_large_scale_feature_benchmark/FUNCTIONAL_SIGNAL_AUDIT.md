# Which added features actually change the logit?

We measured observed-background singleton replacements relative to the fitting mean. The material absolute-logit thresholds were 0.0001 for Wikipedia and 0.0005 for Reddit. The confirmation ring audit sampled four coordinates per increment on each of 24 links, independently of selected explanations. These rows are repeated measurements within links. We additionally replaced all 172 cells of each of the 12 enrolled event rows.

| dataset | width | cells | fraction_material | mean_absolute |
|---|---|---|---|---|
| reddit | 72 | 96 | 0.64583 | 0.0043134 |
| reddit | 144 | 96 | 0.65625 | 0.0038772 |
| reddit | 288 | 96 | 0.60417 | 0.0038172 |
| reddit | 576 | 96 | 0.625 | 0.0040258 |
| reddit | 1152 | 96 | 0.60417 | 0.0090664 |
| wiki | 72 | 96 | 0.58333 | 0.0078064 |
| wiki | 144 | 96 | 0.625 | 0.0014049 |
| wiki | 288 | 96 | 0.32292 | 0.00031984 |
| wiki | 576 | 96 | 0.45833 | 0.0011091 |
| wiki | 1152 | 96 | 0.42708 | 0.00055602 |

The full-reachability audit drew up to two events per route/depth/feasibility stratum and four uniform coordinates per event on three development links per dataset. Inverse inclusion probabilities give the following estimated counts. They are noisy estimates of material singleton effects at one reference. A zero sample count in a large stratum can shift the estimate substantially. They are not exhaustive functional counts.

| dataset | query | estimated_material_coordinates | reachable_coordinates | sampled_cells | fraction |
|---|---|---|---|---|---|
| reddit | 513342 | 1376 | 36980 | 24 | 0.037209 |
| reddit | 519346 | 13008 | 32164 | 24 | 0.40441 |
| reddit | 525350 | 11330 | 26832 | 20 | 0.42228 |
| wiki | 127558 | 2902.5 | 4128 | 28 | 0.70312 |
| wiki | 128686 | 3096 | 3.7553e+06 | 72 | 0.00082444 |
| wiki | 129815 | 9739.5 | 3.9538e+06 | 56 | 0.0024633 |

The enriched development challenge screened up to four events per structural stratum with native whole-row removal. It prioritized deep events above threshold, then filled remaining slots by measured magnitude. Screening used development links only and cost extra native evaluations. 18 donor slots were enrolled. Whole-event materiality does not imply that any particular sampled coordinate is material. [Screened events and timings](tables/signal.csv) · [Enrolled donor effects](tables/enrichment_selection.csv) · [Weighted raw draws](tables/population_signal.csv) · [Confirmation audits](tables/independent_signal.csv)

[Figure 4](figures/04_signal.png) · [Figure 14](figures/14_signal_strata.png)
