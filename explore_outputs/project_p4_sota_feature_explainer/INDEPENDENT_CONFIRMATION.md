# Frozen independent evaluation

Source, objective, panel, candidates and stopping rules were locked at 2026-11-21T15:57:57Z. All 192 main target/seed/budget cases produced exactly k valid addresses. Analysis clusters budgets and seeds within the target query, using 12,000 bootstrap resamples. Adjacent-pair intervals preserve more shared history. Both estimates remain conditional on the two frozen datasets and the available checkpoints. Model architecture changes with dataset.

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

| dataset | method | metric | n | diff | lo | hi | blocks_lo | blocks_hi | lower |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki | P2 | panel | 12 | 0.000121839 | -0.000100734 | 0.000372933 | -0.000134797 | 0.000393462 | 0.5 |
| wiki | P2 | unseen | 12 | 0.00587178 | 0.000444778 | 0.0131567 | 0.000491283 | 0.0120653 | 0.25 |
| wiki | P2 | warm_s | 12 | -0.0455186 | -0.0705102 | -0.0220661 | -0.0805734 | -0.0172018 | 0.916667 |
| reddit | P2 | panel | 12 | -0.000560149 | -0.00227718 | 0.000916543 | -0.00213028 | 0.000725314 | 0.5 |
| reddit | P2 | unseen | 12 | -0.0011267 | -0.00633924 | 0.00396066 | -0.00688009 | 0.00382883 | 0.5 |
| reddit | P2 | warm_s | 12 | -0.0128583 | -0.0191168 | -0.00789044 | -0.0164968 | -0.00936645 | 0.916667 |

## Cross-cohort donor audit

The registered unseen panel excluded all fitting-bank values for the same query. A cross-cohort release audit found that 15/96 Wikipedia and 5/96 Reddit donor vectors in the primary game repeated values previously observed on other links. With each selected mask frozen, we applied a stricter filter to the original reserved donor stream, excluding all fitting rows and fitted means across cohorts, and every previously evaluated development reference projected onto the target coordinates. Each game still had eight distinct qualifying vectors. The supplemental replay added 4,314 native verification worlds across all seeds and widths. It did not affect selection, tuning, or the registered endpoints.

With cross-cohort value exclusion, Reddit unseen means were 0.05561 for P4 and 0.06094 for panel-guided Owen. The P4 minus Owen difference was −0.00533 [−0.01046, −0.00023]. Wikipedia P4 deteriorated relative to P2 by 0.00976 [0.00055, 0.02464]. Reddit P4 minus P2 was −0.00090 [−0.00605, 0.00410]. These stricter results preserve the qualitative conclusions.

## Native dependency coverage

Wikipedia confirmation donors ranged from direct attention to a longest traced recurrent path of 13 updates. A maximum per link can describe a mixed-path feature pool. It does not quantify how much influence traveled the longest route. Reddit uses two attention layers. [Donor event paths](tables/confirmed_depths.csv) · [Results by link and path depth](tables/depth_outcomes.csv)

## Wider 96-coordinate challenge

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.02061 | 0.0959027 | -0.0525125 | 26.5 | 2.5 | 0.0578831 |
| reddit | P3 | 0.0983779 | 0.0935745 | 0.0323091 | 40 | 1 | 0.0645472 |
| reddit | P4 | 0.0205081 | 0.0906335 | -0.0555959 | 19 | 1 | 0.0427511 |
| reddit | matched | 0.0206269 | 0.097207 | -0.0658308 | 19 | 1 | 0.0389398 |
| wiki | P2 | 0.00255587 | 0.0872695 | -0.0524257 | 25.5 | 2.58333 | 0.159517 |
| wiki | P3 | 0.0289017 | 0.101745 | -0.0268239 | 40 | 1 | 0.179356 |
| wiki | P4 | 0.00254061 | 0.0868577 | -0.0504771 | 19 | 1 | 0.124454 |
| wiki | matched | 0.00201123 | 0.0759598 | -0.0508998 | 19 | 1 | 0.123494 |

The wider game enrolls the same three events with 32 coordinates each on only two fresh links per dataset. Wikipedia includes all three checkpoints. This limited extension cannot establish long-range or more-event generalization. The qualified checkpoint registry and the reused QIEA model store cover Wikipedia and Reddit. We found no third dataset with a qualified raw-feature replay and frozen predictor. No new predictor was trained. Exact two-link results are reported separately. [Freeze record](locks/freeze.json) · [Independent exact games](EXACT_OPTIMALITY.md) · [Link-specific outcomes](tables/by_query.csv)
