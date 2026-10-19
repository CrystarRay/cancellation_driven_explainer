# Why TGAT history paths cancel: top attention, Value and root bypass

2026-10-15. Candidate-only controlled mechanism experiment. Original two-layer TGAT checkpoints, Wikipedia/Reddit, K=10. No training or vendor edits.

## Main finding in plain language

Top attention reweighting is not required for a substantial subset of the observed cancellations under these controlled interventions. On the independent new queries, fixed-attention retention is **68.2% [61.8,74.2] on Wikipedia and 62.3% [53.8,70.9] on Reddit**. Attention-only retention is **23.0% [17.5,28.7] and 15.4% [9.8,21.5]**. Fixed-attention retention is higher by paired contrasts in every development/new dataset set.

Value-only retention is 32.8%/12.6%; root-bypass-only retention is 4.8%/3.0%. Thus the V+R fixed-attention result should not be renamed a Value-only mechanism. Multiple channel combinations can generate cancellation, and attention-only cancellation also exists. The result localizes an important distinction in TOP consumption of history; it does not yet explain all learned sign directions or predict when cancellation will occur.

These percentages describe retention of a thresholded behavior on event–query readouts, averaged within query. They are NOT additive causal contributions. Turning channels off can also create new qualified cases, so raw counts and full-positive retention are separately shown below.

## What was actually separated

The same deleted event B can change several lower-layer history representations. As before, choose one physical packet p using its local change norm before top outcomes; c contains all the other effective packets. Measure exact deletion effects with p, c or both changing.

This experiment separates how the TOP aggregation layer uses those changed histories:

- **W:** top attention distributions from query/keys.
- **V:** projected neighbor Value content.
- **R:** root state in the attention residual and merger. Root-to-query belongs to W.

All 8 combinations are saved. “Attention fixed” allows V and R changes while W stays fixed. “Attention only” allows W changes while V and R stay fixed. Value-only and root-only arms prevent root bypass from being mislabeled as Value content.

**Important scope:** lower-layer attention still recomputes normally. Freezing the TOP weights does not freeze every softmax in the recursive model. This does not isolate learned weights, root LayerNorm versus merger, or each decoder nonlinearity individually.

The frozen reference deletes B directly at the top but holds lower histories fixed. Thus direct removal/support renormalization is identical across arms; weights are not copied from an unmasked distribution containing B. For an ancestor-only B, the reference equals the unmasked top distribution. The vendor’s all-masked behavior is preserved.

## Main results on independent new queries

Each dataset has 100 development queries reused from the preceding new-query study and another 100 newly selected queries. New contexts/targets exclude all previous selected contexts/targets and inherited exclusions. Histories/endpoints can still overlap, and checkpoints/test-time frame are unchanged.

| New set | Arm | Qualified readouts / eligible | Queries with cancellation | Query-weighted rate [95% CI] | Retention of full-model positives [95% CI] |
|---|---|---:|---:|---|---|
| wikipedia | full | 434/1815 | 93/100 | 22.8% [20.4,25.3] | 100.0% [100.0,100.0] |
| wikipedia | fixed_attention | 424/1815 | 93/100 | 22.5% [19.8,25.3] | 68.2% [61.8,74.2] |
| wikipedia | attention_only | 214/1815 | 84/100 | 12.9% [10.8,15.0] | 23.0% [17.5,28.7] |
| wikipedia | value_only | 252/1815 | 76/100 | 13.0% [10.7,15.4] | 32.8% [26.9,38.7] |
| wikipedia | root_only | 28/1815 | 27/100 | 1.5% [1.0,2.0] | 4.8% [2.6,7.6] |
| wikipedia | attention_value | 368/1815 | 91/100 | 20.4% [18.0,22.9] | 53.1% [46.5,59.5] |
| wikipedia | attention_root | 303/1815 | 94/100 | 18.3% [16.0,20.5] | 41.6% [36.0,47.3] |
| wikipedia | direct_only | 0/1815 | 0/100 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |
| reddit | full | 262/958 | 76/100 | 28.1% [23.4,33.2] | 100.0% [100.0,100.0] |
| reddit | fixed_attention | 251/958 | 63/100 | 24.5% [19.6,29.6] | 62.3% [53.8,70.9] |
| reddit | attention_only | 118/958 | 53/100 | 13.0% [9.5,16.9] | 15.4% [9.8,21.5] |
| reddit | value_only | 73/958 | 33/100 | 4.6% [3.1,6.3] | 12.6% [7.9,17.9] |
| reddit | root_only | 22/958 | 20/100 | 1.3% [0.8,1.9] | 3.0% [1.5,4.7] |
| reddit | attention_value | 201/958 | 72/100 | 22.4% [17.9,27.1] | 51.8% [43.7,59.9] |
| reddit | attention_root | 161/958 | 69/100 | 17.1% [13.6,20.7] | 34.2% [27.0,41.9] |
| reddit | direct_only | 0/958 | 0/100 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |

Rates average the qualified fraction inside each eligible query, then average queries. Retention instead uses full-model qualifying readouts inside each query, then averages only queries with a full-model positive. It is not a fraction of model influence and is not pooled readout prevalence.

A qualified cancellation requires >=2 physical history packets and a stable focal; isolated indirect effects oppose each other with absolute magnitude >=.01 logit each; blocking one group increases both indirect-effect magnitude and COMPLETE deletion-effect magnitude by >=.01. These thresholds were unchanged.

## Frozen decision gates

| Criterion | Replicated in development AND new queries on BOTH datasets? |
|---|---|
| attention_only: >=10 qualifying queries/set | PASS |
| fixed_attention: >=10 qualifying queries/set | PASS |
| root_only: >=10 qualifying queries/set | PASS |
| value_only: >=10 qualifying queries/set | PASS |
| Substantial fixed-attention retention: >=30 full-positive queries, mean>=50%, lower CI>30% | PASS |

The fixed-attention existence gate tests whether top attention reweighting is required for every observed cancellation. Passing falsifies that universal requirement; it does not prove that W is irrelevant in any individual full-model case.

| Set | Fixed-attention minus attention-only retention [paired 95% CI] |
|---|---|
| wikipedia / development | +53.2 [+44.1,+61.6] percentage points |
| wikipedia / replication | +45.2 [+36.1,+54.0] percentage points |
| reddit / development | +42.7 [+31.8,+52.6] percentage points |
| reddit / replication | +47.0 [+35.9,+57.9] percentage points |

Higher retention is supported consistently only if the paired lower interval is >0 in every dataset/set. Frozen verdict: **True**. Neither a high retention nor a significant contrast is a unique causal contribution percentage.

## Development results

| Set | Arm | Qualified readouts | Qualifying queries | Rate [95% CI] | Retention [95% CI] |
|---|---|---:|---:|---|---|
| wikipedia | full | 471 | 95 | 26.6% [23.5,29.7] | 100.0% [100.0,100.0] |
| wikipedia | fixed_attention | 480 | 88 | 25.7% [22.3,29.1] | 72.7% [66.1,78.8] |
| wikipedia | attention_only | 240 | 79 | 12.9% [10.9,15.1] | 19.5% [14.8,24.5] |
| wikipedia | value_only | 277 | 77 | 14.0% [11.6,16.4] | 35.4% [29.2,41.8] |
| wikipedia | root_only | 29 | 23 | 1.5% [0.9,2.2] | 4.2% [2.5,6.2] |
| reddit | full | 283 | 76 | 24.0% [20.0,28.1] | 100.0% [100.0,100.0] |
| reddit | fixed_attention | 260 | 69 | 21.7% [17.5,26.3] | 66.6% [58.9,74.0] |
| reddit | attention_only | 170 | 70 | 16.2% [12.8,19.8] | 23.9% [17.4,30.9] |
| reddit | value_only | 74 | 36 | 4.8% [3.2,6.7] | 13.7% [8.7,19.4] |
| reddit | root_only | 21 | 19 | 1.1% [0.7,1.6] | 3.7% [2.0,5.6] |

## Exact examples

Illustrations below are selected AFTER outcomes, not prediction successes: first new-query old-context full-positive readout that remains qualified with top attention fixed, in locked query/event order.

| Dataset / query / B | Arm | Direct-only d0 | Only focal dp | Only complement dc | All packets da | Indirect ep / ec |
|---|---|---:|---:|---:|---:|---|
| wikipedia/135717/125811 | full | +0.14656 | +0.12824 | +0.15971 | +0.14191 | -0.01833 / +0.01315 |
| wikipedia/135717/125811 | fixed_attention | +0.14656 | +0.13147 | +0.16693 | +0.15211 | -0.01509 / +0.02036 |
| wikipedia/135717/125811 | attention_only | +0.14656 | +0.14387 | +0.12471 | +0.12100 | -0.00269 / -0.02185 |
| wikipedia/135717/125811 | value_only | +0.14656 | +0.13147 | +0.16235 | +0.14732 | -0.01509 / +0.01579 |
| wikipedia/135717/125811 | root_only | +0.14656 | +0.14656 | +0.15341 | +0.15341 | +0.00000 / +0.00685 |
| reddit/624789/501392 | full | -0.15945 | -0.18860 | -0.09460 | -0.12079 | -0.02915 / +0.06485 |
| reddit/624789/501392 | fixed_attention | -0.15945 | -0.17874 | -0.11561 | -0.13300 | -0.01929 / +0.04384 |
| reddit/624789/501392 | attention_only | -0.15945 | -0.17094 | -0.14097 | -0.15127 | -0.01149 / +0.01848 |
| reddit/624789/501392 | value_only | -0.15945 | -0.15945 | -0.11561 | -0.11561 | +0.00000 / +0.04384 |
| reddit/624789/501392 | root_only | -0.15945 | -0.17874 | -0.15945 | -0.17874 | -0.01929 / +0.00000 |

d=unmasked logit−intervened deleted logit. ep=dp−d0,ec=dc−d0,ea=da−d0. All interventions preserve the same unmasked prediction within a context. Exact nonlinear path interaction is J=ea−ep−ec; opposing isolated effects alone do not imply their arithmetic sum equals the combined effect.

## Sampling modulation and alternate context

| New set | Arm | Forced-new-context rate [95% CI] | Queries where sampling changes cancellation |
|---|---|---|---:|
| wikipedia | full | 24.9% [22.2,27.7] | 78/100 |
| wikipedia | fixed_attention | 23.4% [20.6,26.5] | 78/100 |
| wikipedia | attention_only | 12.1% [10.2,14.1] | 52/100 |
| wikipedia | value_only | 13.8% [11.3,16.6] | 57/100 |
| wikipedia | root_only | 1.7% [1.1,2.3] | 11/100 |
| reddit | full | 29.8% [25.0,35.0] | 61/100 |
| reddit | fixed_attention | 23.4% [18.7,28.4] | 45/100 |
| reddit | attention_only | 11.5% [8.2,15.1] | 30/100 |
| reddit | value_only | 4.2% [2.8,5.9] | 22/100 |
| reddit | root_only | 1.0% [0.6,1.5] | 5/100 |

Sampling modulation means old/new qualified labels differ AND recursive-gain changes by >=.01 for the same B/focal. Contexts use the same timestamp and ordinary forced admission. No temporal-specific mechanism is established, and no predeclared prevalence/modulation gate is added after outcomes.

## Descriptive physical-path composition

This breakdown of the specified cells is descriptive, not an extra preregistered gate. If V+R qualifies but neither singleton qualifies, the combination is needed under this threshold; that does NOT by itself establish a large nonlinear interaction.

| New set | Fixed-attention positives | Focal is root | Also Value-only positive | Also root-only positive | Neither singleton qualifies | Full-positive intersection / same orientation |
|---|---:|---:|---:|---:|---:|---|
| wikipedia | 424 | 80 | 182 | 28 | 214 | 310 / 310 |
| reddit | 251 | 83 | 52 | 21 | 178 | 180 / 179 |

Same orientation means the focal indirect effect has the same sign with W fixed as in the full model; since both qualify, the complement opposes it in both. Counts are pooled readouts and are not the query-weighted retention percentages above.

## Channel interactions

For ea (all physical packets changing), exact W/V/R factorial singleton, pair and triple terms are saved for EVERY readout; they reconstruct every channel cell exactly. These are conditional finite differences, not unique independent causes. Signed/absolute descriptive medians and p90 are in the analysis JSON; all raw terms remain available.

| New set | Exact channel finite difference | Median absolute magnitude | Absolute p90 |
|---|---|---:|---:|
| wikipedia | W | 0.017069 | 0.113870 |
| wikipedia | V | 0.034237 | 0.189190 |
| wikipedia | R | 0.017999 | 0.160044 |
| wikipedia | W×V | 0.001989 | 0.041075 |
| wikipedia | W×R | 0.000470 | 0.014727 |
| wikipedia | V×R | 0.000637 | 0.026861 |
| wikipedia | W×V×R | 0.000223 | 0.010883 |
| reddit | W | 0.027967 | 0.135260 |
| reddit | V | 0.034216 | 0.169649 |
| reddit | R | 0.035506 | 0.198008 |
| reddit | W×V | 0.002714 | 0.019335 |
| reddit | W×R | 0.002137 | 0.017436 |
| reddit | V×R | 0.001593 | 0.021159 |
| reddit | W×V×R | 0.000863 | 0.011027 |

Magnitude distributions are descriptive and readout-weighted. Medians of absolute interaction terms do not establish their absence; sizeable tail interactions remain. They do not say whether opposition first arises in LayerNorm, merger or decoder.

## Validation and limitations

- All 71 regression tests pass, including channel isolation, native hooks, all-masked behavior and factorial inversion.
- Every full-deletion readout in BOTH contexts is checked against native no-backfill inference. Development full physical effects additionally reproduce the archived study.
- First three panel readouts in every query/context independently run native module hooks for focal/complement/all, across ALL8 channel cells. Smoke2 exactly repeats full-run first two cases.
- Independent audit verifies raw algebra/labels, paths/focal choice, exclusions and SHA256 selection order, query-bootstrap intervals, full replay, archive/source/asset hashes and gates. Status: **PASS**.
- Both datasets/sets and protocol/source/assets were globally locked before any channel outcome. No outcome-dependent case replacement, route search, hypothesis reversal, model training or classifier fitting.
- Internal hybrid activations need not correspond to naturally reachable histories. Fixed-attention survival supports a top-layer mechanism distinction, not a new law or all-TGNN generalization.
- The previous positive-overlap “when” condition remains FAILED. This experiment does not validate an advance predictor of cancellation.

## Artifacts

- [Protocol](PREREG_TGAT_CANCELLATION_CHANNELS.md)
- [Figure PNG](TGAT_CANCELLATION_CHANNELS.png) / [PDF](TGAT_CANCELLATION_CHANNELS.pdf)
- [Analysis](results/tgat_cancellation_channels_analysis.json)
- [Independent audit](results/tgat_cancellation_channels_audit.json)
- [Commands](runs/tgat_cancellation_channels/command.sh)
- [Tests](runs/tgat_cancellation_channels/tests.txt)
- [Global lock](results/tgat_cancellation_channels_lock.json)
- Raw plans, source archives, smoke and full outcomes: `results/{dataset}_cancellation_channels_*`.
