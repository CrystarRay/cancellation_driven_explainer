# Why TGAT history paths cancel: LayerNorm and downstream activation gates

2026-10-15. Candidate-only conditional activation study, original two-layer TGAT/K10 Wikipedia/Reddit checkpoints. No training, vendor changes, TGN experiment or novelty claim.

## Result in plain language

The tested downstream changes are not needed for many of the same-direction cancellations. Freezing LayerNorm statistics and BOTH ReLU masks while leaving top attention normal retains **82.0% [76.5,87.1] of original-model positives on Wikipedia and 81.4% [73.9,88.2] on Reddit**, in the existing replication cohorts.

Freezing top attention as well retains **66.6% [60.1,72.8] /58.2% [49.4,66.8] relative to the ORIGINAL full model**. Relative to the already-fixed-attention condition, the corresponding retention is **85.6% [80.9,89.9] /85.5% [79.4,91.0]**. These denominators differ and the rates are not multiplicative or causal contribution shares.

In that final control, fixed trained transformations map the two physical history changes to opposite score directions, and their signed effects add. Thus changing the tested top normalization statistics or ReLU activation regions is not required to generate those cancellations under the conditional intervention. It does not follow that normalization, ReLU, or lower-layer nonlinearities are irrelevant to learning the representations or to other cases.

None of the three dynamic-step substantial-requirement gates passed. All-frozen existence and substantial oriented-retention gates passed in both attention conditions across both datasets and both existing cohorts.

| Frozen operations; same ORIGINAL-model denominator | Wikipedia existing replication | Reddit existing replication |
|---|---:|---:|
| freeze_ln, normal attention | 83.8% [78.5,88.6] | 76.8% [68.4,84.6] |
| freeze_merger_relu, normal attention | 92.7% [88.8,96.0] | 94.3% [89.9,97.8] |
| freeze_decoder_relu, normal attention | 94.0% [90.8,96.7] | 90.3% [83.9,95.5] |
| freeze_all, normal attention | 82.0% [76.5,87.1] | 81.4% [73.9,88.2] |
| freeze_all AND fixed top attention | 66.6% [60.1,72.8] | 58.2% [49.4,66.8] |

All percentages require the same sign orientation and qualification, averaged within query then across original-positive queries; confidence intervals resample queries. This table includes descriptive original-model comparisons and does not introduce additional success gates.

## Question

Does opposing historical influence require the TOP LayerNorm to update its statistics, the top root mergers to change their ReLU activation masks, or the final prediction network to change its ReLU mask? Alternatively, can the same event still cancel through an exactly affine downstream mapping?

## Experiment and what the controls mean

Use the SAME 400 queries (100 development +100 named replication cases per dataset) and locked focal physical history packet p/complement c from the previous channel experiment. Both cohorts have known prior full/channel labels. They are reused cohorts, not a newly selected prospective sample for this follow-up. All new intervention outcomes followed a new global source/asset/protocol lock.

Run two attention conditions, normal and fixed-TOP-attention (previous bits7/6), crossed with ALL8 subsets of three clamps:

- **L:** freeze both endpoints’ top attention LayerNorm mean/variance.
- **M:** freeze both endpoints’ top root-merger ReLU masks.
- **D:** freeze the final affinity network’s ReLU mask.

Each frozen ReLU uses its reference open/closed mask times the CURRENT preactivation. It is not a constant-output patch; an open unit can transmit a negative changed preactivation. Fixed LayerNorm uses the native reference output plus reference scale times input change. This preserves the reference exactly while freezing normalization statistics.

The reference is direct-only deletion of B with lower histories frozen. All cells share d0 and the native unmasked factual logit. Clamps act on deletion-condition computations; this is not one globally affine retrained model. Lower-layer attention and nonlinearities still recompute natively. Only fixed top attention +LMD gives an affine map from the additive physical-path boundary changes to the score.

## Main results in the existing replication cohorts

**Oriented retention** requires the readout to remain qualified AND its focal/complement signs to remain the same. Denominator: native-downstream positives within the SAME attention condition, averaged within query then across queries with positives. A clamp can create new positives or reverse directions; these do not count as retained mechanism.

| Dataset | Attention condition | Frozen operations | Qualified / eligible readouts | Qualifying queries | Oriented retention [95% CI] | Retention relative to original full TGAT, descriptive |
|---|---|---|---:|---:|---|---|
| wikipedia | dynamic_attention | native | 434/1815 | 93/100 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| wikipedia | dynamic_attention | freeze_ln | 437/1815 | 94/100 | 83.8% [78.5,88.6] | 83.8% [78.5,88.6] |
| wikipedia | dynamic_attention | freeze_merger_relu | 429/1815 | 92/100 | 92.7% [88.8,96.0] | 92.7% [88.8,96.0] |
| wikipedia | dynamic_attention | freeze_decoder_relu | 485/1815 | 92/100 | 94.0% [90.8,96.7] | 94.0% [90.8,96.7] |
| wikipedia | dynamic_attention | freeze_ln_merger | 429/1815 | 92/100 | 82.0% [76.9,86.8] | 82.0% [76.9,86.8] |
| wikipedia | dynamic_attention | freeze_ln_decoder | 483/1815 | 93/100 | 83.7% [78.7,88.1] | 83.7% [78.7,88.1] |
| wikipedia | dynamic_attention | freeze_both_relus | 476/1815 | 91/100 | 90.8% [86.5,94.5] | 90.8% [86.5,94.5] |
| wikipedia | dynamic_attention | freeze_all | 478/1815 | 93/100 | 82.0% [76.5,87.1] | 82.0% [76.5,87.1] |
| wikipedia | fixed_attention | native | 424/1815 | 93/100 | 100.0% [100.0,100.0] | 68.2% [61.8,74.2] |
| wikipedia | fixed_attention | freeze_ln | 421/1815 | 92/100 | 87.1% [82.4,91.4] | 66.5% [60.0,72.7] |
| wikipedia | fixed_attention | freeze_merger_relu | 413/1815 | 93/100 | 93.8% [90.9,96.3] | 66.6% [60.3,72.6] |
| wikipedia | fixed_attention | freeze_decoder_relu | 478/1815 | 93/100 | 94.3% [91.7,96.6] | 70.8% [64.3,76.9] |
| wikipedia | fixed_attention | freeze_ln_merger | 409/1815 | 92/100 | 83.9% [78.8,88.7] | 64.4% [57.9,70.7] |
| wikipedia | fixed_attention | freeze_ln_decoder | 470/1815 | 93/100 | 87.3% [83.0,91.3] | 68.3% [61.8,74.3] |
| wikipedia | fixed_attention | freeze_both_relus | 474/1815 | 92/100 | 92.4% [88.8,95.3] | 69.5% [63.0,75.7] |
| wikipedia | fixed_attention | freeze_all | 461/1815 | 94/100 | 85.6% [80.9,89.9] | 66.6% [60.1,72.8] |
| reddit | dynamic_attention | native | 262/958 | 76/100 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| reddit | dynamic_attention | freeze_ln | 258/958 | 72/100 | 76.8% [68.4,84.6] | 76.8% [68.4,84.6] |
| reddit | dynamic_attention | freeze_merger_relu | 263/958 | 76/100 | 94.3% [89.9,97.8] | 94.3% [89.9,97.8] |
| reddit | dynamic_attention | freeze_decoder_relu | 271/958 | 75/100 | 90.3% [83.9,95.5] | 90.3% [83.9,95.5] |
| reddit | dynamic_attention | freeze_ln_merger | 266/958 | 73/100 | 81.6% [74.1,88.4] | 81.6% [74.1,88.4] |
| reddit | dynamic_attention | freeze_ln_decoder | 265/958 | 71/100 | 77.1% [69.1,84.5] | 77.1% [69.1,84.5] |
| reddit | dynamic_attention | freeze_both_relus | 285/958 | 79/100 | 91.9% [86.6,96.5] | 91.9% [86.6,96.5] |
| reddit | dynamic_attention | freeze_all | 278/958 | 73/100 | 81.4% [73.9,88.2] | 81.4% [73.9,88.2] |
| reddit | fixed_attention | native | 251/958 | 63/100 | 100.0% [100.0,100.0] | 61.9% [53.2,70.6] |
| reddit | fixed_attention | freeze_ln | 252/958 | 64/100 | 86.5% [80.1,92.2] | 58.4% [49.5,67.2] |
| reddit | fixed_attention | freeze_merger_relu | 253/958 | 65/100 | 96.8% [94.4,98.8] | 65.1% [56.6,73.5] |
| reddit | fixed_attention | freeze_decoder_relu | 260/958 | 65/100 | 94.3% [89.9,97.8] | 61.4% [52.9,69.6] |
| reddit | fixed_attention | freeze_ln_merger | 251/958 | 64/100 | 87.1% [81.5,92.0] | 56.7% [47.9,65.5] |
| reddit | fixed_attention | freeze_ln_decoder | 260/958 | 64/100 | 86.6% [80.3,92.1] | 58.4% [49.7,67.0] |
| reddit | fixed_attention | freeze_both_relus | 268/958 | 67/100 | 93.8% [89.4,97.4] | 64.0% [55.6,72.2] |
| reddit | fixed_attention | freeze_all | 264/958 | 65/100 | 85.5% [79.4,91.0] | 58.2% [49.4,66.8] |

The original-full column always uses original normal-attention/native-downstream positives as its denominator; it is descriptive, not another preregistered gate. Rates on ALL eligible readouts, ordinary label-only retention, created positives, sign-preserving counts and the second context are all saved in the analysis JSON. No rate is a causal contribution percentage.

A qualifying cancellation keeps the previous definition: >=2 physical packets, stable p, opposing isolated indirect effects >=.01 logit each, max(|ep|,|ec|)−|ea|>=.01 AND max(|dp|,|dc|)−|da|>=.01. These are two separate maxima: the group whose blocking maximizes the indirect gain need NOT be the group maximizing the complete-effect gain. We do not add a stronger same-blocked-group requirement after seeing outcomes.

## Preregistered gates

| Attention condition | Gate | Result across BOTH datasets and BOTH existing cohorts |
|---|---|---|
| dynamic_attention | native: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_ln: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_merger_relu: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_decoder_relu: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_ln_merger: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_ln_decoder: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_both_relus: >=10 qualifying queries/set | PASS |
| dynamic_attention | freeze_all: >=10 qualifying queries/set | PASS |
| dynamic_attention | All-frozen oriented retention: >=30 native-positive queries, mean>=50%, lower CI>30% | PASS |
| dynamic_attention | freeze_ln: single clamp oriented retention<=50%, upper CI<70% | FAIL |
| dynamic_attention | freeze_merger_relu: single clamp oriented retention<=50%, upper CI<70% | FAIL |
| dynamic_attention | freeze_decoder_relu: single clamp oriented retention<=50%, upper CI<70% | FAIL |
| fixed_attention | native: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_ln: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_merger_relu: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_decoder_relu: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_ln_merger: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_ln_decoder: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_both_relus: >=10 qualifying queries/set | PASS |
| fixed_attention | freeze_all: >=10 qualifying queries/set | PASS |
| fixed_attention | All-frozen oriented retention: >=30 native-positive queries, mean>=50%, lower CI>30% | PASS |
| fixed_attention | freeze_ln: single clamp oriented retention<=50%, upper CI<70% | FAIL |
| fixed_attention | freeze_merger_relu: single clamp oriented retention<=50%, upper CI<70% | FAIL |
| fixed_attention | freeze_decoder_relu: single clamp oriented retention<=50%, upper CI<70% | FAIL |

The “substantially required” wording is restricted to this conditional clamp, anchor and behavior threshold. It does not establish unique or universal natural necessity. Losing cancellation in an intervention can reflect changed propagation rather than prove that a layer originally created the sign opposition.

## Exact affine mechanism check

Let x contain both endpoints’ pre-LayerNorm states and root-merger inputs. With LMD frozen, downstream scoring is exactly affine in x: each indirect effect is g·(x_reference−x_changed). When top attention is also fixed, the p and c boundary changes add, so ea=ep+ec up to float32 error. This is an exact surrogate identity, not a first-order forecast of the original nonlinear model.

An independent implementation derives g directly from native-captured ReLU masks and the trained linear matrices, without calling the new replay or autograd coefficient function. It checks 772 readout/mode combinations from the first2 queries of each cohort/dataset, both contexts and ALL panel events. Maximum projected-effect error=2.32e-06 logit; status **PASS**.

| Set | Attention | All-frozen qualified readouts | Oriented retention [95% CI] | Maximum physical interaction |
|---|---|---:|---|---:|
| wikipedia/development | dynamic_attention | 519 | 82.6% [77.9,87.0] | 0.268267 |
| wikipedia/development | fixed_attention | 535 | 86.3% [82.1,90.0] | 2.86102e-06 |
| wikipedia/replication | dynamic_attention | 478 | 82.0% [76.5,87.1] | 0.276148 |
| wikipedia/replication | fixed_attention | 461 | 85.6% [80.9,89.9] | 2.86102e-06 |
| reddit/development | dynamic_attention | 280 | 76.0% [68.1,83.3] | 0.103795 |
| reddit/development | fixed_attention | 281 | 83.0% [75.9,89.2] | 2.38419e-06 |
| reddit/replication | dynamic_attention | 278 | 81.4% [73.9,88.2] | 0.0558 |
| reddit/replication | fixed_attention | 264 | 85.5% [79.4,91.0] | 2.6226e-06 |

Dynamic-top-attention +LMD is affine only AFTER attention; its boundary changes may still interact through softmax/content multiplication, so physical J need not vanish. Fixed-top-attention +LMD isolates opposition that survives even without changing the downstream normalization statistics or activation regions.

## Concrete examples

Illustrations are outcome-selected for explanation, not prediction: first existing-replication query/event in locked query/numeric-event order that qualifies in the original full model, the fixed-attention native readout, AND the fully clamped fixed-attention readout with the same path signs. If none exists, no replacement illustration is manufactured.

| Dataset / query / B | Computation | ep | ec | ea | Complete-effect blocking gain |
|---|---|---:|---:|---:|---:|
| wikipedia/135717/125811 | Original TGAT | -0.018326 | +0.013146 | -0.004654 | 0.017800 |
| wikipedia/135717/125811 | Fixed attention | -0.015088 | +0.020364 | +0.005548 | 0.014817 |
| wikipedia/135717/125811 | Fixed attention +LMD | -0.015677 | +0.038956 | +0.023278 | 0.015678 |
| wikipedia/135717/125811 | Analytic affine projections | -0.015678 | +0.038955 | +0.023278 | — |
| reddit/624789/501392 | Original TGAT | -0.029145 | +0.064854 | +0.038665 | 0.067811 |
| reddit/624789/501392 | Fixed attention | -0.019291 | +0.043838 | +0.026454 | 0.045745 |
| reddit/624789/501392 | Fixed attention +LMD | -0.015861 | +0.036047 | +0.020185 | 0.036046 |
| reddit/624789/501392 | Analytic affine projections | -0.015861 | +0.036046 | +0.020185 | — |

Here d=unmasked logit−intervened deletion logit; ep=dp−d0,ec=dc−d0,ea=da−d0. The opposing projections show what “push” and “pull” mean under a fixed learned mapping. Hidden vectors themselves have no intrinsic positive/negative prediction meaning, and negative cosine is not required for opposite scalar projections.

## Native nonlinear response monitors (descriptive)

| Existing replication set | Attention | abs(std ratio−1), median /p90 | Merger gate-flip fraction, median /p90 | Decoder gate-flip fraction, median /p90 |
|---|---|---|---|---|
| wikipedia | dynamic_attention | 0.001127 /0.01367 | 0 /0.02907 | 0.005814 /0.0407 |
| wikipedia | fixed_attention | 0.001067 /0.01247 | 0 /0.02326 | 0.005814 /0.03488 |
| reddit | dynamic_attention | 0.001256 /0.01267 | 0 /0.02326 | 0.005814 /0.02326 |
| reddit | fixed_attention | 0.0009982 /0.01075 | 0 /0.02326 | 0.005814 /0.02326 |

These monitors pool eligible route operations; they are not independent samples, causal necessity tests, or validated advance predictors.

## What this answers and what remains open

- The all8-cell intervention distinguishes changing LayerNorm statistics, merger activation regions and decoder activation regions; it does not silently combine them into “nonlinearity.”
- Affine survival, if observed, establishes that dynamic downstream normalization/gate changes are not needed for those same-direction cancellations under this conditional experiment. It does not explain why training learned a particular readout direction.
- Where cancellation disappears, the result identifies dependence on a clamp in context; it does not prove the opposition was first created in that operation.
- The representation changes still come from native lower historical computation. Whether their directions can be predicted from a simple history property remains unresolved. The previous positive-overlap condition remains failed.
- No unique causal percentages, newly selected cohort replication, cross-architecture generalization, temporal-specificity or novelty claim.

## Validation and artifacts

- 75 regression tests pass, including native/reference identities, a nonconstant frozen ReLU gate, large-change exact affine reconstruction, native hooks for ALL clamp/attention cells and cleanup.
- Every event/context native-downstream result matches archived channel bits7/6; original full deletion also matches native no-backfill inference. Fixed first3 events/query/context independently run p/c/all through native module hooks for ALL16 attention/clamp cells.
- First2 smoke cases exactly repeat in each full run. Unmasked own-anchor error<=1e-6; direct-reference/prior/native/affine/boundary-additivity errors<=1e-5; no tolerance relaxation.
- Independent raw-algebra/provenance/bootstrap/gate audit: **PASS**. Independent native-capture analytic coefficient audit: **PASS**.
- A pre-lock test failed on an unavailable torch.flatnonzero API; changed the test to torch.nonzero, reran all75 tests, and preserved the failure log. No scientific result was used for that correction.

- [Protocol](PREREG_TGAT_CANCELLATION_NONLINEARITY.md)
- [Figure PNG](TGAT_CANCELLATION_NONLINEARITY.png) /[PDF](TGAT_CANCELLATION_NONLINEARITY.pdf)
- [Analysis](results/tgat_cancellation_nonlinearity_analysis.json)
- [Raw audit](results/tgat_cancellation_nonlinearity_audit.json)
- [Independent affine audit](results/tgat_cancellation_nonlinearity_affine_audit.json)
- [Commands](runs/tgat_cancellation_nonlinearity/command.sh)
- [Tests](runs/tgat_cancellation_nonlinearity/tests.txt)
- [Global lock](results/tgat_cancellation_nonlinearity_lock.json)
- Full raw cases, smoke records and source archives: `results/{dataset}_cancellation_nonlinearity_*`.
