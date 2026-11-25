# Sparse historical features that preserve temporal graph predictions

P4 returns original historical feature addresses and verifies their joint effect in the frozen model. It used one backward pass and at most 19 selection worlds. On 24 fresh links, it ran faster than P2 on both datasets. The registered superiority and quality-preserving efficiency tests against P2 did not pass. Wikipedia unseen-reference fidelity deteriorated. On Reddit, P4 improved unseen-reference retention relative to a much more expensive objective-matched Owen search, while comparable panel quality remained uncertain.

## Independent benchmark

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P | 0.0103913 | 0.0583146 | -0.0407972 | 22 | 1 | 0.043793 |
| reddit | P2 | 0.00915227 | 0.0554622 | -0.0396559 | 24.6875 | 2.35417 | 0.0542155 |
| reddit | P3 | 0.0457019 | 0.0879751 | -0.000265515 | 40 | 1 | 0.0618087 |
| reddit | P4 | 0.00859212 | 0.0543355 | -0.0361904 | 18.9375 | 1 | 0.0413573 |
| reddit | matched | 0.00810557 | 0.0555651 | -0.0402026 | 18.875 | 1 | 0.0402705 |
| reddit | owen_panel | 0.00838484 | 0.0599481 | -0.044004 | 2653.6 | 0 | 2.03945 |
| wiki | P | 0.00238218 | 0.0655804 | -0.00213371 | 22 | 1 | 0.175793 |
| wiki | P2 | 0.0020624 | 0.0611202 | -0.00239711 | 23.4792 | 2.39583 | 0.210579 |
| wiki | P3 | 0.0209047 | 0.0836356 | 0.0171886 | 40 | 1 | 0.252604 |
| wiki | P4 | 0.00218424 | 0.066992 | -0.0021728 | 18.9375 | 1 | 0.16506 |
| wiki | matched | 0.00207325 | 0.0632871 | -0.00225184 | 18.9167 | 1 | 0.161079 |
| wiki | owen_panel | 0.00167343 | 0.0663008 | -0.0023238 | 1844.31 | 0 | 5.96984 |

Panel and unseen are mean absolute retention errors in logits. Suppression is signed in the factual target direction. Negative values mean removal strengthened that prediction on average. Warm seconds include the amortized verification time. Estimates average k=4,8,16,32 and all available seeds within dataset; all six methods above cover the same links.

## Paired effect sizes

| dataset | method | metric | n | diff | lo | hi | blocks_lo | blocks_hi | lower |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | matched | panel | 12 | 0.000110995 | -5.97873e-05 | 0.000272241 | 3.91162e-05 | 0.000192503 | 0.333333 |
| wiki | matched | unseen | 12 | 0.00370491 | 0.000148055 | 0.00812334 | -0.000126138 | 0.00774287 | 0.25 |
| wiki | P2 | panel | 12 | 0.000121839 | -0.000100734 | 0.000372933 | -0.000134797 | 0.000393462 | 0.5 |
| wiki | P2 | unseen | 12 | 0.00587178 | 0.000444778 | 0.0131567 | 0.000491283 | 0.0120653 | 0.25 |
| wiki | P3 | panel | 12 | -0.0187204 | -0.0323641 | -0.00937068 | -0.030021 | -0.0102779 | 1 |
| wiki | P3 | unseen | 12 | -0.0166436 | -0.0332196 | -0.00362965 | -0.0299142 | -0.00356352 | 0.916667 |
| wiki | owen_panel | panel | 12 | 0.000510807 | 0.000117677 | 0.00107265 | 0.000101809 | 0.00105781 | 0.25 |
| wiki | owen_panel | unseen | 12 | 0.000691226 | -0.00536662 | 0.00609957 | -0.00424178 | 0.00549085 | 0.25 |
| reddit | matched | panel | 12 | 0.000486545 | -0.000746279 | 0.00156409 | -0.000768408 | 0.00165709 | 0.333333 |
| reddit | matched | unseen | 12 | -0.00122955 | -0.00643264 | 0.00328417 | -0.00627256 | 0.00357167 | 0.666667 |
| reddit | P2 | panel | 12 | -0.000560149 | -0.00227718 | 0.000916543 | -0.00213028 | 0.000725314 | 0.5 |
| reddit | P2 | unseen | 12 | -0.0011267 | -0.00633924 | 0.00396066 | -0.00688009 | 0.00382883 | 0.5 |
| reddit | P3 | panel | 12 | -0.0371098 | -0.0622348 | -0.0152393 | -0.0613967 | -0.0151919 | 0.916667 |
| reddit | P3 | unseen | 12 | -0.0336395 | -0.0687935 | -0.0108206 | -0.0613405 | -0.0119544 | 0.75 |
| reddit | owen_panel | panel | 12 | 0.000207279 | -0.00224632 | 0.00244032 | -0.00212015 | 0.00259397 | 0.25 |
| reddit | owen_panel | unseen | 12 | -0.00561257 | -0.0106732 | -0.000503746 | -0.00811869 | -0.0031917 | 0.666667 |

A positive error difference favors the comparator. Confidence limits are query-cluster percentiles, with adjacent-link block sensitivity reported alongside. These are comparator-specific intervals without family-wide multiplicity control. The Owen transfer result is secondary. All losses, including worst-panel, upper-tail and unsigned removal, are available per link, budget and seed. [Full comparison](SOTA_COMPARISON.md) · [Reference transfer](REFERENCE_GENERALIZATION.md)

## Do the results survive stricter donor separation?

The registered unseen panel excluded all fitting-bank values for the same query. A cross-cohort release audit found that 15/96 Wikipedia and 5/96 Reddit donor vectors in the primary game repeated values previously observed on other links. With each selected mask frozen, we applied a stricter filter to the original reserved donor stream, excluding all fitting rows and fitted means across cohorts, and every previously evaluated development reference projected onto the target coordinates. Each game still had eight distinct qualifying vectors. The supplemental replay added 4,314 native verification worlds across all seeds and widths. It did not affect selection, tuning, or the registered endpoints.

With cross-cohort value exclusion, Reddit unseen means were 0.05561 for P4 and 0.06094 for panel-guided Owen. The P4 minus Owen difference was −0.00533 [−0.01046, −0.00023]. Wikipedia P4 deteriorated relative to P2 by 0.00976 [0.00055, 0.02464]. Reddit P4 minus P2 was −0.00090 [−0.00605, 0.00410]. These stricter results preserve the qualitative conclusions.

[tables/strict_paired.csv](tables/strict_paired.csv)

## Comprehensiveness as a secondary endpoint

| dataset | method | suppression | absolute | floor_attainment |
| --- | --- | --- | --- | --- |
| reddit | P2 | -0.0396559 | 0.109812 | 0.229167 |
| reddit | P3 | -0.000265515 | 0.0691064 | 0.354167 |
| reddit | P4 | -0.0361904 | 0.108443 | 0.208333 |
| reddit | matched | -0.0402026 | 0.109878 | 0.1875 |
| reddit | owen_panel | -0.044004 | 0.109638 | 0.1875 |
| wiki | P2 | -0.00239711 | 0.0532998 | 0.291667 |
| wiki | P3 | 0.0171886 | 0.0357274 | 0.4375 |
| wiki | P4 | -0.0021728 | 0.0534623 | 0.305556 |
| wiki | matched | -0.00225184 | 0.0534595 | 0.305556 |
| wiki | owen_panel | -0.0023238 | 0.0536641 | 0.284722 |

The weakest panel suppression must exceed 0.001 on Wikipedia or 0.003 on Reddit to attain the reported floor. Magnitude alone can increase when removal strengthens the factual class.

## What the exact games revealed

| dataset | method | regret | worlds |
| --- | --- | --- | --- |
| reddit | P | 0.0133478 | 22 |
| reddit | P2 | 0 | 26.5 |
| reddit | P3 | 0.0639087 | 40 |
| reddit | P4 | 0 | 19 |
| reddit | backward | 0.0214049 | 69.75 |
| reddit | greedy | 0.00469397 | 45 |
| reddit | matched | 0 | 19 |
| reddit | owen_panel | 0 | 120.25 |
| wiki | P | 0.000153472 | 22 |
| wiki | P2 | 0.000167649 | 19 |
| wiki | P3 | 0.00103615 | 39 |
| wiki | P4 | 0.000149972 | 17.5 |
| wiki | backward | 0.000101464 | 51.75 |
| wiki | greedy | 0 | 30.5 |
| wiki | matched | 3.26062e-05 | 17.75 |
| wiki | owen_panel | 3.26062e-05 | 89 |

Enumerated optima use native feature replacements and the same three-reference panel objective as the regret calculation. The small experiments cover two links per dataset and cannot certify optimality in the 72-coordinate game. [Exact optima](EXACT_OPTIMALITY.md) · [Pareto frontier](EXACT_PARETO_FRONTIER.md)

## Method and development

P4 linearizes the contribution of omitted historical coordinates over 25 fitting reference vectors, searches for a k-feature start, and checks up to two exchange rounds on a three-reference native panel. It reports the factual signed local derivative times the factual-minus-fit-mean difference. All six families ran. The held-out tournament selected the fitting-bank start. Adding double swaps and replacing the start with a simpler RMS rule failed the transfer guardrail. Pruning removed three redundant native worlds. [Algorithm and pseudocode](FINAL_ALGORITHM.md) · [Research tree](RESEARCH_TREE.md) · [Pruning](PRUNING_RESULTS.md)

## Research questions

1. **How close were P2 and P3 to the exact optimum?** Mean eight-cell confirmation regret was 0.000168 and 0.001036 on Wikipedia, and 0 and 0.06391 on Reddit. P3 actively trades sufficiency for suppression.

2. **Which algorithms reduced regret efficiently?** On Reddit the 19-world P4 and equal-budget control reached the exact tested optimum. On Wikipedia the simple matched control averaged 0.0000326 regret, below P4’s 0.000150. Native greedy had essentially zero Wikipedia mean regret at higher cost.

3. **When did greedy or local exchange fail?** Individual steps optimize the current cardinality and can exclude the true optimum later. Reddit forward greedy averaged 0.00469 small-game regret, backward 0.02140. Native enumeration found two strict-to-tolerance one-swap traps on confirmation.

4. **Did the beam help?** A two-parent beam failed to improve panel error on both development datasets. Its search breadth reduced probes available for any one incumbent.

5. **Did double swaps escape local minima?** Yes in the exhaustive landscape: both confirmation one-swap traps admitted a double swap. Adding double proposals to the bank initializer improved combination-cohort panel error but breached the donor-transfer guardrail on both datasets.

6. **Did residual calibration improve efficiency?** At 22 development selection worlds measured intercepts reduced panel error from 0.00430 to 0.00284 on Wikipedia and from 0.01875 to 0.01244 on Reddit. The pruning cohort retained this component.

7. **Were current-mask gradients worth the cost?** They reduced development Reddit error to 0.01063 from 0.01244 while increasing worlds from 22 to 28. They failed to provide a consistent competitive transfer gain in selection.

8. **Did local regression help?** Ridge changed Wikipedia development panel error from 0.00284 to 0.00283 and Reddit from 0.01244 to 0.01200. The tournament gave no reproducible advantage across both datasets.

9. **Did differentiable masks improve discrete explanations?** No consistent improvement. On Reddit the projected mask had soft error 0.0430 and hard error 0.1000. One native exchange stage lowered discrete error to 0.0264 but exceeded the control’s cost and error.

10. **Which reference objective transferred best?** The fitting-bank mean initializer had the best unseen mean among tested reference variants on Reddit development. It failed to transfer this advantage versus P2 on Wikipedia confirmation. No universal ordering emerged.

11. **Did adaptive reference acquisition beat random expansion?** Some targeted panels improved means on individual datasets, but there was no consistent two-dataset gain under equal native panel size. The final method uses the same three native references as the control.

12. **Did batching and caching preserve fidelity?** Six-world batching took 0.0219 vs 0.0438 s on Wikipedia and 0.00541 vs 0.01536 s on Reddit. Native parity was within 1.2e−6 on both. First/repeat four-query workloads demonstrate cache reuse separately.

13. **Did attribution search beat gradient-only initialization?** Only for selected comparisons. On Wikipedia wrapped midpoint had panel error 0.00195 and wrapped gradient 0.00217. On Reddit wrapped Owen had 0.00941 and wrapped gradient 0.00983. Acquisition costs and unseen error vary.

14. **Which methods led at low and high budgets?** One factual gradient gives a cheap ranking. The matched residual search uses about 19 worlds and had the best full-cohort Reddit panel mean. At high cost, three-reference Owen had the best full-cohort Wikipedia panel mean.

15. **Which components combined?** The fitting-bank initializer and native residual exchange survived selection. Adding separately promising double swaps violated the unseen guardrail. The bank start itself lost to a simple gradient start on some independent endpoints.

16. **What did pruning remove?** Only the three all-replaced target replays. Five other removal candidates failed the registered joint tolerance.

17. **Did pruning preserve quality?** Yes. All 192 independent full-size selections matched the unpruned policy. The three-world saving follows from the frozen policy’s dependence on measured incumbent residuals.

18. **What was independent performance versus P2 and P3?** Wikipedia panel means P4/P2/P3 were 0.00218/0.00206/0.02090, Reddit 0.00859/0.00915/0.04570. P3 achieved stronger predicted-class suppression on both datasets. See the confidence intervals and absolute removal table below.

19. **Did P4 beat objective-matched Owen search?** On Reddit P4 improved unseen mean by 0.00561 [0.00050, 0.01067] logits and used much less time. P4 panel error was 0.00021 higher with a wide interval. Wikipedia panel performance favored Owen by 0.00051 [0.00012, 0.00107].

20. **How did it compare with IG, gradients and ablation?** P4 obtained lower panel error than all three Top-k rankings on both datasets. Giving the rankings the same search procedure substantially narrowed the gaps. Some wrapped rankings had better Wikipedia panel or donor results.

21. **Which datasets showed a win?** Neither met the registered P2 primary or quality-preserving efficiency criterion. The observed donor benefit versus expensive Owen search was specific to Reddit.

22. **Did it generalize to unseen references?** Unseen mean error exceeded panel error on both datasets. Relative to P2, Wikipedia deteriorated by 0.00587 [0.00044, 0.01316]. The Reddit change was −0.00113 [−0.00634, 0.00396].

23. **What was the strongest validated advantage?** Pruning eliminated three native selection worlds at identical verified fidelity, including the independent datasets. The Reddit comparison with panel Owen supports a specific latency and unseen-error tradeoff.

24. **What limits the inference?** Only 12 independent links per dataset, overlapping prefixes, one Reddit checkpoint, two exact/wider links per dataset, three enrolled events and eight withheld values per main game. The measured runtime depends on batching and process history.

25. **Is this a strong class-project contribution?** Yes as an executable, falsifiable sparse-selection benchmark and competitive explainer with exact regret and measured pruning. Evidence does not establish universal superiority or justify a broad state-of-the-art claim.

## Reproduction and evidence

[Run the explainer and reproduce the study](REPRODUCE.md) · [Native example](examples/wiki_144936.json) · [Numerical checks](NUMERICAL_VALIDATION.md) · [Measured costs](COMPUTE_COST.md) · [Figures](FIGURES.md) · [Next experiment](NEXT_EXPERIMENT.md)
