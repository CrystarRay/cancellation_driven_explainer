# Can endpoint-balanced history reuse predict strong cancellation?

2026-10-15. **Fixed positive condition: FAILS.** New Wikipedia/Reddit100+100
query contexts, original frozen TGAT checkpoints. Candidate-only non-training experiment.

The preselected positive endpoint-balance property does not pass the two-dataset prediction gate. Retain any positive association separately from the failed reliability criterion; do not invert the score or try another property in this run.

## Hypothesis and primary held-out result

For historical event B, count physical first-layer packets containing B on the
target's two endpoints, n0/n1. The single score is 2min(n0,n1)/(n0+n1). Direction
is fixed positive: more balanced reuse predicts more cancellation. Count each
physical packet once, never split Key/Value into two independent histories.
Fixed groups are low<.5 and high>=.5; no new-set quantiles or threshold tuning.

| New query set | Positive balance-score AUROC [95% query bootstrap CI] | Brier improvement from adding balance [95% paired CI] | Fixed condition gate |
|---|---:|---:|---|
| Reddit | 0.6403 [0.5979, 0.6779] | 0.0069 [0.0004, 0.0138] | Fail |
| Wikipedia | 0.6701 [0.6348, 0.7028] | 0.0082 [0.0044, 0.0120] | Pass |

Gate required causal-existence replication, >=20 eligible queries in each fixed
group, positive score AUROC>=.65 with lower CI>.50, paired Brier-improvement lower
CI>0, and positive development-fitted coefficient, on BOTH datasets. Its thresholds
were fixed before development fitting and all new outcomes. Failure of any part
is a failed condition gate. No inverse-score rescue or alternate-property search.

Both new sets show positive discrimination beyond chance and positive incremental
Brier improvement beyond the fixed controls. The only unmet component is Reddit's
raw-score AUROC0.6403, below the prespecified0.65. Its combined diagnostic-model
AUROC0.6720 is reported separately and cannot substitute for the raw-score gate.
This supports an initial predictive historical-property candidate, with the
declared two-dataset reliability criterion still unfulfilled.

| New query set | Low-balance query-weighted cancellation rate [95% CI] | High-balance rate [95% CI] |
|---|---:|---:|
| Reddit | 0.2297 [0.1772, 0.2869] | 0.4280 [0.3496, 0.5114] |
| Wikipedia | 0.1113 [0.0812, 0.1452] | 0.3288 [0.2885, 0.3680] |

## Comparison and interpretation

Two logistic diagnostics were fitted only on the original extensively examined
exact-cancellation100+100 development queries: four existing controls versus
those controls plus balance. Controls are path count, pair frequency and normalized
focal/complement local-deletion-change budgets. Query weights sum to one, pooled
development-only weighted standardization, L2=.01,2000 steps of .1, unpenalized
intercept. Frozen standardized balance coefficient=0.409902. No tuning.

| Held-out set | Controls Brier | Controls+balance Brier | Controls / controls+balance AUROC |
|---|---:|---:|---:|
| Reddit | 0.210694 | 0.203807 | 0.5690 / 0.6720 |
| Wikipedia | 0.174890 | 0.166670 | 0.6140 / 0.6929 |

The raw balance score uses pre-deletion sampler membership and endpoint identity,
with no full masked logit, gradient, route effect or B-dependent readout projection.
The full evaluation procedure is model-assisted: eligibility/focal p use a local
first-layer deletion change, and fitted controls include local budgets. Thus this
is not a wholly raw-history-only predictor. A successful association would still
not establish a causal history condition, training origin, temporal specificity,
architectural generality or novelty over existing neural path cancellation.

Motivation came from different role-dependent readouts; endpoint balance is an
unproven structural proxy. Counts do not encode the signs of actual path readouts.
The earlier positive surrounding-overlap hypothesis remains failed.

## Label and coverage

Primary labels use the original NONLINEAR TGAT old context and unchanged exact
physical-packet criterion: >=2 packets/stable focal; ep/ec opposite and both
abs>=.01; recursive blocking gain AND complete deletion-effect blocking gain>=.01.
This is not just opposite gradient terms or cancellation in an affine surrogate.
Unmasked computation is identical across within-context route interventions.
The forced new context is retained as a secondary context-modulation readout.

- Reddit: 79/100 queries have qualified old-context cancellation; 278/960 eligible event-query readouts qualify. Low/high score groups cover 94/39 queries (a query can contribute to both). Prior inventory: 55 files; excluded 500 contexts/500 targets.
- Wikipedia: 91/100 queries have qualified old-context cancellation; 399/1718 eligible event-query readouts qualify. Low/high score groups cover 89/65 queries (a query can contribute to both). Prior inventory: 78 files; excluded 618 contexts/649 targets.

Selections retain the original SHA256 structural priority in the last15% positive
query frame, recentK10, no-backfill and targeted retained-event panel from the
existing gate-clock planner. This is not the whole receptive field/all events.
All100 cases per dataset remain; no score quota or outcome-based replacement.
New targets/context nodes exclude every prior dataset-specific selection and
query-bearing artifact; other endpoints and historical events can still overlap.
These are new queries on existing datasets/checkpoints, not future-time/new-model
generalization. Query-cluster10000-bootstrap intervals (seed20261015) remain
descriptive because cross-query histories can be dependent. AUROC pools eligible
event-query pairs; Brier and group rates give each nonempty query equal weight.

## Integrity and execution

- 84/84 regression checks pass, including no full-deletion outcome access during
 feature preparation, physical-packet counting and query exclusion metadata.
- Both datasets' features, groups and model predictions were saved and globally
 locked before ANY new full-query masked/route outcome, including smoke.
- All 4 smoke cases repeat exactly in final100+100. Native full/frozen/route clamp
 errors meet unchanged1e-6 unmasked/1e-5 native bounds.
- Independent audit reconstructs every old-context packet membership from native
 unmasked inference; checks raw d0/dp/dc/da labels for both contexts; independently
 refits the diagnostic models and recomputes AUC via ranks, query bootstrap,
 Brier/group rates and gates; validates source/asset/inventory hashes. PASS.
- One preparation submission requesting6GiB was rejected before any job started
 because Slurm advertises placeholder RealMemory=1MiB. Requests then followed the
 existing no-memory-request convention; actual MaxRSS is recorded. No scientific
 rule, selection or outcome was changed. See submission_note.txt and accounting.
- 4 single-compute-thread CPU jobs, zero GPU/TGAT training/vendor changes. Actual
 branch and dirty source bytes are archived; HEAD alone is not the full anchor.
 This is an internal repository audit, not a third-party reproduction.

## Artifacts

- [Frozen protocol](PREREG_TGAT_CANCELLATION_BALANCE.md)
- [Analysis](results/tgat_cancellation_balance_analysis.json), [independent audit](results/tgat_cancellation_balance_audit.json)
- [Global prediction lock](results/tgat_cancellation_balance_lock.json), [frozen models](results/tgat_cancellation_balance_models.json)
- [Figure PNG](TGAT_CANCELLATION_BALANCE.png) / [PDF](TGAT_CANCELLATION_BALANCE.pdf)
- [Commands](runs/tgat_cancellation_balance/command.sh), [audit source](runs/tgat_cancellation_balance/audit.py), [run summary](runs/tgat_cancellation_balance/run_summary.json)
- Per-dataset results/*_cancellation_balance_{selection,features,smoke2,outcomes}.json;
 source archives beside features. All raw8-way/p/c/all effects retained.

Implementation: [cancellation_balance.py](../../src/sampling_cliff/cancellation_balance.py).
