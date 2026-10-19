# Why historical paths oppose: content directions versus effective readout directions

2026-10-15. Candidate-only conditional mechanism study, original frozen two-layer TGAT/K10 Wikipedia/Reddit checkpoints. Existing400 queries; no training, vendor change, TGN experiment, new cohort or novelty claim.

## Main finding

**Different effective readout directions can sustain much of the same opposing historical influence even when all history changes point in one common direction.** With the prespecified focal direction, same-history qualified oriented retention is **58.9% [51.9,65.9] on Wikipedia and 58.5% [49.2,67.8] on Reddit**, in the existing replication cohorts. Unifying readout directions instead retains **28.5% [22.3,35.2] /36.3% [27.0,46.1]**.

The threshold-free opposing-sign retention is **64.0%/63.3%** with same history direction, versus **32.6%/43.4%** with same readout direction. Thus the difference is not merely a result of falling below the .01 qualification threshold. Projection magnitudes are separately reported; fixed vector norms do not imply fixed scalar effects.

This supports a concrete conditional explanation: the same event changes several first-layer history packets, and the trained, role-dependent effective readouts can map the same-direction history change to opposite score directions. Different history-change directions also sustain cancellation in a smaller subset. Neither factor is uniquely or universally necessary, and learning those directions remains unexplained.

## What was held fixed and changed

Reuse the same400 prior queries:100 development and100 named existing-replication queries per dataset, same retained-event panels, focal p/complement c, no-backfill, direct mask, and fixed-clock old/new root samples. Both cohorts have examined previous labels; these are new intervention outcomes on existing cases, not a newly selected prospective validation cohort.

Use the previously validated fixed-TOP-attention + fixed top LayerNorm statistics/merger-ReLU/decoder-ReLU reference. Lower historical computation stays native. The comparison is within this conditional affine mechanism, not the original globally nonlinear network.

For each physical packet j in the SHARED first-layer encoder space, record its historical deletion change delta_j and its exact effective readout vector a_j. Its scalar indirect effect is a_j·delta_j. Root packets enter the raw-query residual and merger; neighbor packets enter Value projection, head weighting and output projection. Both endpoints use the same encoder feature coordinates, so these vectors can be compared before their role-specific transformations.

| Cell | History changes | Effective readouts | Individual L2 magnitudes |
|---|---|---|---|
| actual | Original directions | Original directions | Original |
| same_history_direction | Common donor direction | Original directions | Preserved |
| same_readout_direction | Original directions | Common donor direction | Preserved |
| both_same | Common donor direction | Common donor direction | Preserved |

Primary donor is the already locked focal p, so p’s own scalar effect is identical in all4cells; only the complement changes its directional relation to p. Donor choice was not optimized on direction outcomes. A separately prespecified stable nonfocal donor diagnoses direction-choice dependence.

**Both-common zero opposition is algebraically forced:** all packet effects share one common cosine with nonnegative norm multipliers. It is a sanity check, not a discovered mechanism or evidence of nonlinear interaction.

## Main results: existing replication cohorts, primary donor, old context

| Dataset | Cell | Qualified / defined eligible | Qualifying queries | Same-orientation qualified retention [95% CI] | Sign-opposition retention [95% CI], no magnitude threshold |
|---|---|---:|---:|---|---|
| wikipedia | actual | 461/1815 | 94/100 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| wikipedia | same_history_direction | 455/1815 | 91/100 | 58.9% [51.9,65.9] | 64.0% [57.1,70.7] |
| wikipedia | same_readout_direction | 213/1815 | 86/100 | 28.5% [22.3,35.2] | 32.6% [26.1,39.3] |
| wikipedia | both_same | 0/1815 | 0/100 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |
| reddit | actual | 264/958 | 65/100 | 100.0% [100.0,100.0] | 100.0% [100.0,100.0] |
| reddit | same_history_direction | 256/958 | 62/100 | 58.5% [49.2,67.8] | 63.3% [53.7,72.5] |
| reddit | same_readout_direction | 123/958 | 59/100 | 36.3% [27.0,46.1] | 43.4% [33.9,53.4] |
| reddit | both_same | 0/958 | 0/100 | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] |

Qualification retains the previous physical-packet criterion:>=2 packets/stable focal; ep/ec opposite and both>=.01 magnitude; max(|ep|,|ec|)−|ea|>=.01 AND max(|dp|,|dc|)−|da|>=.01. The two gains use separate maxima; the maximizing blocked group need not be the same.

Retention uses actual-AFFINE positives in each query, then averages positive-containing queries. It does not use the original full nonlinear TGAT positives as denominator and is not a causal contribution share. All-eligible rates, label-only retention, created positives and opposition surviving without qualification are separately saved.

## Direction selection sensitivity and coverage

Alternate donor is the largest old-context local deletion-change norm among nonfocal packets present in both contexts; ties use group/row. It is chosen without inspecting the new direction outcomes. Undefined/zero donors remain missing with no outcome-dependent replacement.

| Set / donor | Physical eligible | Undefined donor readouts / affine positives missed | Positive queries in retention | Same-history oriented retention [95% CI] | Same-readout oriented retention [95% CI] |
|---|---:|---|---:|---|---|
| wikipedia/development/focal | 1826 | 0 /0 | 93 | 60.1% [53.9,66.2] | 30.0% [24.3,36.2] |
| wikipedia/development/alternate | 1826 | 99 /2 | 93 | 49.4% [43.1,55.5] | 22.0% [16.1,28.3] |
| wikipedia/replication/focal | 1815 | 0 /0 | 94 | 58.9% [51.9,65.9] | 28.5% [22.3,35.2] |
| wikipedia/replication/alternate | 1815 | 198 /6 | 93 | 54.4% [48.0,60.9] | 24.6% [18.1,31.5] |
| reddit/development/focal | 1147 | 0 /0 | 70 | 59.0% [50.4,67.4] | 32.5% [24.2,41.3] |
| reddit/development/alternate | 1147 | 170 /8 | 69 | 45.2% [36.5,54.1] | 23.6% [16.1,31.8] |
| reddit/replication/focal | 958 | 0 /0 | 65 | 58.5% [49.2,67.8] | 36.3% [27.0,46.1] |
| reddit/replication/alternate | 958 | 101 /10 | 62 | 50.0% [40.6,59.1] | 29.5% [20.6,38.9] |

The alternate direction preserves the ordering but changes the numerical retention, and some alternate same-history means are below50%. Thus a universal, donor-independent majority claim is not established. Primary gates remain primary; sensitivity is not a rescue and uses its own explicitly reported coverage.

| Set / donor | Same-history minus same-readout oriented retention, paired query CI |
|---|---|
| wikipedia/development/focal | +30.1 [+19.0,+40.7] percentage points |
| wikipedia/development/alternate | +27.5 [+16.5,+37.7] percentage points |
| wikipedia/replication/focal | +30.4 [+18.3,+41.8] percentage points |
| wikipedia/replication/alternate | +29.8 [+18.4,+41.0] percentage points |
| reddit/development/focal | +26.5 [+11.6,+40.6] percentage points |
| reddit/development/alternate | +21.7 [+6.8,+36.3] percentage points |
| reddit/replication/focal | +22.2 [+5.8,+38.2] percentage points |
| reddit/replication/alternate | +20.5 [+4.7,+35.5] percentage points |

These paired intervals describe this prespecified comparison; they do not prove that readout directions are the dominant cause of every original nonlinear-model cancellation.

## Strength and projection-budget diagnostics

For the original actual-affine positives, normalized cancellation C=(|ep|+|ec|−|ea|)/(|ep|+|ec|). C=0 means no signed cancellation; C=1 is equal opposing effects. Zero budget maps to0. Report C change with paired query intervals; budget medians below pool readouts and are descriptive.

| Existing replication set | Cell | Query-weighted change in C [95% CI] | Median changed/original scalar projection budget |
|---|---|---|---:|
| wikipedia | same_history_direction | -0.205 [-0.257,-0.156] | 0.998 |
| wikipedia | same_readout_direction | -0.408 [-0.453,-0.360] | 1.228 |
| wikipedia | both_same | -0.568 [-0.597,-0.538] | 1.348 |
| reddit | same_history_direction | -0.231 [-0.302,-0.161] | 0.972 |
| reddit | same_readout_direction | -0.375 [-0.450,-0.297] | 1.006 |
| reddit | both_same | -0.583 [-0.623,-0.541] | 1.112 |

Individual vector norms are controlled, not scalar projections. The threshold-free sign/C results distinguish actual loss of opposition from a smaller effect that only loses qualification. A budget median near1 does not exclude amplitude changes in individual readouts.

## Frozen decision gates

| Primary hypothesis across BOTH datasets and BOTH existing cohorts | Result |
|---|---|
| heterogeneous_readouts_alone_exist | PASS |
| heterogeneous_histories_alone_exist | PASS |
| strong_readout_only_persistence | PASS |
| strong_history_only_persistence | FAIL |
| history_direction_dependence_under_focal_intervention | FAIL |
| readout_direction_dependence_under_focal_intervention | PASS |
| both_uniform_algebraic_sanity | PASS |

Existence requires>=10 qualifying queries per set. Strong persistence requires>=30 actual-positive queries, oriented retention>=50%, lower95%CI>30%. Direction-dependence gates require sign-opposition retention<=50%, upper95%CI<70% in all4sets. Dependence is restricted to this focal-direction intervention, not universal necessity. Both-common sanity has no scientific novelty value.

## One concrete example per dataset

For illustration ONLY, choose the first existing-replication query/event in locked query/numeric-event order with actual and same-history qualifying in the same orientation, but no opposite signs under same-readout. Selection is outcome-informed and is not prediction success.

| Dataset / query / B | Cell | Focal ep | Complement ec | Total indirect ea | Qualified |
|---|---|---:|---:|---:|---|
| wikipedia/138196/79883 | actual | +0.029949 | -0.057337 | -0.027388 | True |
| wikipedia/138196/79883 | same_history_direction | +0.029949 | -0.013080 | +0.016870 | True |
| wikipedia/138196/79883 | same_readout_direction | +0.029949 | +0.161573 | +0.191523 | False |
| wikipedia/138196/79883 | both_same | +0.029949 | +0.209891 | +0.239840 | False |
| reddit/624789/501392 | actual | -0.015861 | +0.036046 | +0.020185 | True |
| reddit/624789/501392 | same_history_direction | -0.015861 | +0.028110 | +0.012249 | True |
| reddit/624789/501392 | same_readout_direction | -0.015861 | -0.010751 | -0.026612 | False |
| reddit/624789/501392 | both_same | -0.015861 | -0.005944 | -0.021805 | False |

The primary focal effect stays fixed; the changes in the complement show how direction heterogeneity can sustain or remove the opposition while individual input/readout lengths stay fixed.

## Verification and scope

- All81 regression tests pass: manufactured content-caused versus readout-caused opposition, Householder norm/dot identities, undefined donors, common orthogonal-coordinate invariance, input-only alternate selection and end-to-end native replay.
- Every actual-affine event/route reproduces the previous fixed-attention+LMD records within1e-5. First3 panel events/query/context, both donor schemes, all4cells and p/c/all are independently replayed through native module hooks.
- Readout-direction interventions are changes to effective path-specific affine coefficients. Native verification uses a mathematically equivalent norm-preserving Householder activation rotation. It does not claim that a single shared decoder parameter edit realizes arbitrary independent path coefficients, or that the transformed history is naturally reachable.
- Independent gradient audit uses the PREVIOUS readout implementation and differentiable hidden inputs, never the new geometry coefficient formula: 1418 packet coefficients on 386 first2-query/context readouts; max coefficient error=8.91e-08, native historical delta error=0; status **PASS**.
- Independent full-vector/raw algebra/donor/label/bootstrap/provenance audit status **PASS**. Every coefficient/change vector is saved in a compressed sidecar with explicit indices and SHA256; smoke vector arrays are exact prefixes of full arrays.
- The first auxiliary audit incorrectly required lexicographic JSON traversal to equal numeric vector-append order; corrected to unique, complete vector-index coverage. Original helper and correction note preserved. Coefficient audit I/O was cached after an interrupted slow run. No scientific sources, data, labels, bounds or choices changed.
- Main donor has no undefined physical-eligible readouts in the primary old-context sets; alternate exclusions and positive losses are explicitly counted. Entire400-query cohorts remain intact.
- Same raw hidden coordinates are used for both factors. Results are invariant under a common orthogonal basis rotation, but not claimed invariant under arbitrary reparameterization with a changed norm metric.
- Effects remain conditional on the previously frozen affine mechanism and B-dependent direct-deletion anchor. The experiment does not explain why training learned the weights, establish a raw-history predictor, reverse the failed positive-overlap condition, show temporal specificity or generalize to all TGNNs.

## Artifacts

- [Protocol](PREREG_TGAT_CANCELLATION_GEOMETRY.md)
- [Figure PNG](TGAT_CANCELLATION_GEOMETRY.png) /[PDF](TGAT_CANCELLATION_GEOMETRY.pdf)
- [Analysis](results/tgat_cancellation_geometry_analysis.json)
- [Full-vector audit](results/tgat_cancellation_geometry_audit.json)
- [Independent coefficient audit](results/tgat_cancellation_geometry_coefficient_audit.json)
- [Commands](runs/tgat_cancellation_geometry/command.sh)
- [Tests](runs/tgat_cancellation_geometry/tests.txt)
- [Global lock](results/tgat_cancellation_geometry_lock.json)
- All raw case JSON, compressed vectors, smoke and source archives: `results/{dataset}_cancellation_geometry_*`.
