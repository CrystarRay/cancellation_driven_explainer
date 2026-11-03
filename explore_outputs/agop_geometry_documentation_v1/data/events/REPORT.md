# Geometry explainer versus native MemExplainer

Completed fixed comparison:60 new positive queries,3 history cutoffs,1 frozen original TGN checkpoint.
All11 method/seed variants and both interventions retained; no selected-history outcome tuning.
Mean+AGOP residual is the prespecified main candidate; random controls average four seeds per query.

The main candidate has lower mean strict keep3 error than native MemExplainer, but its paired interval includes zero; it does not consistently improve the mean/random controls or unprojected target gradient. Official-memory-only keep3 favors MemExplainer in mean error. This is mixed evidence, not established geometry-driven superiority.

Important transfer finding: 389/390 local fits have numerical rank below8; 389/390 have fewer than7 positive residual modes. Fixed-budget padded axes are numerically null and cannot all be called learned sensitive directions. The full-span control excludes null axes.

## Primary: remove memory history and neighbor reads

Mean absolute probability error; lower is better.

| Method | keep1 | keep2 | keep3 | keep4 | keep5 |
| --- | --- | --- | --- | --- | --- |
| Native MemExplainer | 0.285720 | 0.273166 | 0.261881 | 0.276492 | 0.241926 |
| Mean direction | 0.253068 | 0.239031 | 0.235066 | 0.218861 | 0.230901 |
| Mean + random (4 seeds) | 0.254361 | 0.249287 | 0.237422 | 0.238762 | 0.236125 |
| Mean + AGOP residual | 0.250681 | 0.242862 | 0.230437 | 0.230558 | 0.251545 |
| Block AGOP top8 | 0.261325 | 0.232195 | 0.251136 | 0.217173 | 0.246165 |
| Block AGOP full span | 0.253744 | 0.237355 | 0.240430 | 0.212219 | 0.234922 |
| Unprojected target gradient | 0.276252 | 0.258511 | 0.226332 | 0.219895 | 0.213661 |
| Recency | 0.302996 | 0.298636 | 0.294366 | 0.274992 | 0.281389 |

## Secondary: replay memory; retain original neighbor reads

Mean absolute probability error; lower is better.

| Method | keep1 | keep2 | keep3 | keep4 | keep5 |
| --- | --- | --- | --- | --- | --- |
| Native MemExplainer | 0.158197 | 0.165665 | 0.139399 | 0.144247 | 0.132752 |
| Mean direction | 0.172336 | 0.190275 | 0.156447 | 0.136611 | 0.153356 |
| Mean + random (4 seeds) | 0.180170 | 0.169776 | 0.158129 | 0.148131 | 0.148293 |
| Mean + AGOP residual | 0.172819 | 0.163896 | 0.157467 | 0.156064 | 0.161795 |
| Block AGOP top8 | 0.169727 | 0.174133 | 0.154977 | 0.157107 | 0.147100 |
| Block AGOP full span | 0.175128 | 0.192064 | 0.143950 | 0.159463 | 0.154927 |
| Unprojected target gradient | 0.178043 | 0.172261 | 0.150802 | 0.142976 | 0.149268 |
| Recency | 0.176266 | 0.172829 | 0.156097 | 0.142164 | 0.131540 |

## Prespecified paired comparisons

Mean+AGOP residual minus control at strict keep3; negative differences favor geometry. Intervals are descriptive node/query bootstrap stratified by timepoint, not independent-training significance.

| control | mean_difference | median_difference | wins | ties | losses | descriptive_ci_low | descriptive_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mean direction | -0.004628 | 0.000000 | 28 | 16 | 16 | -0.031324 | 0.022044 |
| Mean + random (4 seeds) | -0.006985 | 0.000000 | 28 | 10 | 22 | -0.027775 | 0.013961 |
| Unprojected target gradient | 0.004106 | 0.000000 | 29 | 11 | 20 | -0.029938 | 0.040060 |
| Native MemExplainer | -0.031444 | -0.029170 | 33 | 0 | 27 | -0.077730 | 0.014844 |
| Block AGOP top8 | -0.020699 | 0.000000 | 17 | 36 | 7 | -0.037264 | -0.005191 |
| Block AGOP full span | -0.009992 | 0.000000 | 14 | 36 | 10 | -0.025141 | 0.004186 |

## Metrics and timepoint variation

| Method | probability_difference | kl | logit_difference |
| --- | --- | --- | --- |
| Native MemExplainer | 0.261881 | 0.281183 | 1.657366 |
| Mean direction | 0.235066 | 0.252579 | 1.654582 |
| Mean + random (4 seeds) | 0.237422 | 0.255321 | 1.664819 |
| Mean + AGOP residual | 0.230437 | 0.236886 | 1.633587 |
| Block AGOP top8 | 0.251136 | 0.266430 | 1.730338 |
| Block AGOP full span | 0.240430 | 0.255118 | 1.770245 |
| Unprojected target gradient | 0.226332 | 0.228662 | 1.638300 |
| Recency | 0.294366 | 0.329120 | 2.164631 |

Cutoff142000:20 distinct-source queries.

| Method | probability_difference | kl |
| --- | --- | --- |
| Native MemExplainer | 0.292560 | 0.308158 |
| Mean direction | 0.262042 | 0.360541 |
| Mean + random (4 seeds) | 0.235723 | 0.311243 |
| Mean + AGOP residual | 0.243008 | 0.310452 |
| Block AGOP top8 | 0.251339 | 0.324285 |
| Block AGOP full span | 0.247793 | 0.295471 |
| Unprojected target gradient | 0.225074 | 0.246943 |
| Recency | 0.324700 | 0.373503 |

Cutoff146000:20 distinct-source queries.

| Method | probability_difference | kl |
| --- | --- | --- |
| Native MemExplainer | 0.212271 | 0.190973 |
| Mean direction | 0.252034 | 0.229069 |
| Mean + random (4 seeds) | 0.277022 | 0.259315 |
| Mean + AGOP residual | 0.258724 | 0.249653 |
| Block AGOP top8 | 0.300470 | 0.289077 |
| Block AGOP full span | 0.291469 | 0.322115 |
| Unprojected target gradient | 0.259298 | 0.263292 |
| Recency | 0.300311 | 0.331252 |

Cutoff150000:20 distinct-source queries.

| Method | probability_difference | kl |
| --- | --- | --- |
| Native MemExplainer | 0.280812 | 0.344420 |
| Mean direction | 0.191121 | 0.168127 |
| Mean + random (4 seeds) | 0.199521 | 0.195404 |
| Mean + AGOP residual | 0.189581 | 0.150554 |
| Block AGOP top8 | 0.201600 | 0.185927 |
| Block AGOP full span | 0.182027 | 0.147769 |
| Unprojected target gradient | 0.194624 | 0.175751 |
| Recency | 0.258086 | 0.282606 |

## Geometry and surrogate diagnostics

Target-gradient energy retained at candidate-only memory. Nodewise bases are fitted using other partners; the current target pair is excluded. Each probe puts its fitted node at a link endpoint. Actual targets can read that node as a neighbor, so role transfer is an additional limitation. Endpoint/neighbor breakdown is descriptive. Role-specific normalized means use cases with positive role-gradient energy; undefined zero-energy fractions remain in the raw table.

| method | all | endpoint | neighbor |
| --- | --- | --- | --- |
| mean_direction | 0.0930 | 0.2928 | 0.0250 |
| mean_residual | 0.4235 | 0.4626 | 0.5295 |
| agop8 | 0.4235 | 0.4621 | 0.5301 |
| agop_full_span | 0.4035 | 0.4426 | 0.5160 |
| target_gradient | 1.0000 | 1.0000 | 1.0000 |
| mean_random_0 | 0.1268 | 0.3184 | 0.0626 |
| mean_random_1 | 0.1286 | 0.3192 | 0.0659 |
| mean_random_2 | 0.1315 | 0.3247 | 0.0619 |
| mean_random_3 | 0.1290 | 0.3226 | 0.0625 |

Subset selection uses a sum of singleton-removal deltas and direct-neighbor effects. These finite effects need not add. The full surrogate-versus-actual residual table is in surrogate_error.csv. Good local gradient capture alone cannot establish fidelity after large history removal.

Singleton direct-read/memory response scales and candidate-base offsets are in singleton_effect_scales.csv. Selection overlap is in selection_overlap.csv; probability ties need not imply identical event sets.

| method | mean | median | max |
| --- | --- | --- | --- |
| agop8 | 1.87023 | 1.72210 | 6.68061 |
| agop_full_span | 1.89012 | 1.62506 | 9.00375 |
| mean_direction | 1.76100 | 1.43423 | 7.50546 |
| mean_random_average | 1.77866 | 1.59826 | 7.27753 |
| mean_residual | 1.73530 | 1.69782 | 6.65108 |
| memexplainer_native | 1.68325 | 1.24341 | 6.00628 |
| recency | nan | nan | nan |
| target_gradient | 1.76365 | 1.51774 | 8.41597 |

## Definition of methods

For every read node, mean_direction projects the current target gradient onto the signed partner-mean axis. mean_residual adds seven eigenvectors of the mean-orthogonal AGOP. Random adds seven random orthogonal axes (four complete selection runs). agop8 retains the top8 local AGOP axes; agop_full_span retains every positive empirical axis, without eigenvalue weighting. target_gradient retains the unprojected target derivative. All gradient methods share exact singleton measurements and exact squared-surrogate subset search. These are blockwise spaces, not a dense cross-node AGOP. Native MemExplainer retains original attribution and KL selection.

This is a new bridge from the previous mechanism experiment, not an unchanged rerun of its95.17% result or the previous context-averaged AGOP explainer.

RANK_DIAGNOSTIC.json records the severe rank reduction under candidate-only conditioning. When a fit has rank below8, the nominal8D eigenspace contains arbitrary directions in a numerically null space. Consequently full empirical span can have fewer dimensions and need not contain the nominal8D projector. No rank-adaptive retuning was performed after outcomes; full-span was already a prespecified control.

## Qualification and execution

Candidates:range10–90, mean29.68; common support matched native attribution in60/60 cases.
Target-gradient two-step differences:180/180 passed. All60 base and60 singleton state comparisons have zero error. Solvers passed20 native-KL and40 squared-error exhaustive checks.
Complete native forward/state replay for1948 distinct selected histories;6600 finite result rows. All variants locked before evaluation.
Native contribution parity against40 completed original full-trace cases:max error6.64e-11. Original source files and attribution rules unchanged.
Padding event0 had nonzero removed contributions in9 cases:['146051', '146163', '150070', '150472', '150337', '142396', '150274', '146062', '142131']. All remain in the primary tables.
Memory-bounded successful native stage peak RSS4.39GiB; fit2.05GiB; evaluation1.78GiB.
Successful-stage runtime:479.0s. Component timing in COST_SUMMARY.json includes shared measurements and checks, not matched deployment compute.

The first native attempt exceeded the intended16GiB budget (observed70.84GiB) and was terminated. It completed40 cases, preserved in native_memory_attempt/. The replacement performs the same requested native LRP computations in chunks of16, skipping unused record materialization; its40-case parity is required. A subsequent import-name collision was fixed before any calculation; its log is preserved in bounded_import_attempt/. No scientific protocol or selected-history outcome was changed.

## Limits

One Wikipedia checkpoint, positive links only, three shared-graph timepoints. No multi-training-seed, multi-dataset, paper-reproduction or novelty claim. The earlier documented training instability remains a limitation. Geometry uses extra probe queries and is not compute-matched to MemExplainer. Full-history target versus candidate-only base, endpoint-to-neighbor transfer and additive finite-removal approximation are all explicit limits. Random seeds are not extra independent cases.

The complete6600-row full_table.csv retains every seed, event list, probability, KL, logit and surrogate prediction. per_case_table.csv averages only the four random variants for fair paired summaries. Raw fit and selection artifacts, protocol/locks and audits are included.
