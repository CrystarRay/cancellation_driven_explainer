# Exact cancellation between reused historical paths in TGAT

2026-10-15. Candidate-only controlled mechanism study. Original two-layer TGAT Wikipedia/Reddit checkpoints, K=10. No TGAT training, TGN experiment or temporal-specificity claim.

**Exact physical-history cancellation and its context modulation replicate on both new100-query sets.**
**The predeclared positive surrounding-history overlap condition fails.** Its direction was kept fixed; no inverse-score rescue or alternate-property search was performed.

## Plain-language result

The same old event B can appear in several lower-history packets used by the model. Deleting B changes all those packets. We allow that deletion to change one packet, only the other packets, or all packets, while keeping the direct top-level deletion identical. We measure the exact trained model in each case.

A cancellation qualifies only when the two indirect effects oppose each other, each has absolute magnitude at least .01 logit, and blocking one group increases both the indirect effect's magnitude AND the event's complete deletion-effect magnitude by at least .01. Unmasked predictions are identical across route interventions within each context. Context changes themselves may change the unmasked prediction.

The focal physical packet was selected by its local state-change norm before inspecting route outcomes, then kept fixed by event ID across contexts. We did not search route outcomes for the best packet. The other side of the partition contains every other effective packet using B.

## New-query replication

| New query set | Eligible event–query readouts | Qualified readouts | Queries with >=1 cancellation | Query-weighted eligible-readout rate [95% CI] | Existence / prevalence gates |
|---|---:|---:|---:|---:|---|
| Wikipedia, n=100 | 1826 | 471 | 95/100 | 26.6% [23.5,29.7] | Pass / Pass |
| Reddit, n=100 | 1147 | 283 | 76/100 | 24.0% [20.0,28.1] | Pass / Pass |

Readouts are event–query pairs, not independent stream events. Eligibility requires at least two physical packets and a stable focal packet. The rate averages the qualified fraction within each eligible query, then across queries. It is not a percentage of model influence or a prevalence estimate over all historical events.

The existence gate required >=10 distinct queries with a qualified cancellation per dataset. The stronger prevalence descriptor required >=30 queries, query-weighted rate>=20%, and lower CI>10%. These thresholds were frozen before route outcomes.

| Examined development set | Eligible readouts | Qualified readouts | Qualifying queries | Query-weighted rate [95% CI] |
|---|---:|---:|---:|---:|
| Wikipedia, n=100 | 1907 | 425 | 94/100 | 22.6% [19.9,25.5] |
| Reddit, n=100 | 955 | 248 | 76/100 | 25.5% [21.0,30.3] |

## A concrete exact example from each new set

For illustration, choose the first qualified old-context readout in the first new query containing one, in the locked query/event order. This choice uses outcomes and is ONLY an illustration, never a predictive success. Additional native inference verified the first positive readout in EVERY qualifying new query.

| Dataset / target query / B | Focal packet | Frozen direct effect d0 | Only focal changes dp | Only other packets change dc | All packets change da | Gain in complete effect magnitude |
|---|---|---:|---:|---:|---:|---:|
| Wikipedia / 134480 / 129705 | 1/event:134477 | -0.12016 | -0.08213 | -0.13904 | -0.10101 | 0.03803 |
| Reddit / 603230 / 465737 | 0/event:466203 | +0.08580 | +0.12708 | +0.03895 | +0.07939 | 0.04769 |

Here d=unmasked logit−masked logit. Indirect route effects subtract d0: ep=dp−d0, ec=dc−d0, ea=da−d0. The maximum of |dp| and |dc| exceeds |da| by the displayed gain: allowing both groups to transmit the deletion can make the measured complete effect smaller.

## Changing the neighborhood changes cancellation

Compare old and forced-new root samples at the SAME timestamp and for the SAME retained B and fixed focal packet. All other sampling remains native. This is the same-pair ordinary-admission intervention from the gate-clock study; it does not revive a temporal-specific claim.

| New query set | Queries with qualified state transition and gain change>=.01 | Released event–query pairs | Onset event–query pairs | Modulation gate |
|---|---:|---:|---:|---|
| Wikipedia | 70/100 | 100 | 94 | Pass |
| Reddit | 57/100 | 66 | 68 | Pass |

The modulation gate required >=10 queries per dataset. Release/onset counts concern different retained readouts within queries. They are not necessarily sign reversals of B's own contribution. We do not claim a reliable policy for choosing which path to block on unseen cases.

## The fixed overlap condition

The candidate score is mean surrounding-history Jaccard overlap between the focal packet and its other physical packets, excluding B itself. Its direction was fixed positive. Packet selection uses a local one-layer deletion change norm, so the complete procedure includes local model computation; it is not a purely raw-graph-only selection rule.

Two fixed pooled-development logistic diagnostics compare four controls (path count, pair frequency, focal/complement local change budgets) with those controls plus overlap. Both use case-weighted training, L2=.01, development-only standardization,2000 gradient steps of .1, no tuning. TGAT parameters remain frozen.

The fitted standardized overlap coefficient was -0.129202. This is a fixed gate component, known before new outcomes. The planned new-query stage still independently replicates the causal effect and evaluates the frozen predictors; it does not rescue a positive-direction property with a negative coefficient.

| New set | Positive overlap-score AUROC [95% query-cluster CI] | Controls Brier | Controls+overlap Brier | Brier improvement [95% paired CI] | Fixed condition gate |
|---|---:|---:|---:|---:|---|
| Wikipedia | 0.43784 [0.39971,0.47485] | 0.192549 | 0.192169 | 0.00038 [-0.00076,0.00153] | Fail |
| Reddit | 0.46619 [0.41812,0.50984] | 0.182658 | 0.182490 | 0.00017 [-0.00177,0.00213] | Fail |

The condition gate required causal-existence replication, >=20 distinct eligible queries per fixed score group, positive-score AUROC>=.65 with lower CI>.50, Brier-improvement lower CI>0 and a positive fitted overlap coefficient on both datasets. A negative/inverse association cannot be renamed a successful positive hypothesis.

All new-query groups use the frozen thresholds in the classifier artifact, not a new-set median. The nested exact-summary helper also emits a descriptive current-set median under the inherited key `overlap_development_median`; that field is not used for prediction or grouping. The outer `threshold` and `group_contexts` fields describe the actual frozen test.

| New set | Low/high group query coverage | Low overlap cancellation rate [95% CI] | High overlap cancellation rate [95% CI] |
|---|---:|---:|---:|
| Wikipedia | 99/92 | 30.6% [27.0,34.1] | 19.5% [15.3,24.0] |
| Reddit | 95/64 | 28.5% [23.6,33.9] | 17.4% [12.5,23.0] |

## Projection cancellation versus physical reuse

All eight R/K/V subsets are saved. R includes projected Query, attention residual and merger root input. K and V are two projections of the same neighbor history; opposite K/V effects alone do not establish cancellation between distinct history packets.

The physical test changes an entire packet: K and V together for a neighbor packet, or the full root-state route for a root packet. Direct top deletion of B is identical in every comparison. A single-use event cannot have a nonempty physical complement; its zero physical-cancellation rate is therefore not evidence that reuse uniquely causes the phenomenon.

| New set | Qualified physical cancellations with absolute J <=25% of isolated budget | Projection cancellation among single-physical-path readouts |
|---|---:|---:|
| Wikipedia | 437/471 | 4/421 |
| Reddit | 273/283 | 12/1101 |

J=ea−ep−ec is exact nonlinear interaction. The25% tag is descriptive, not a replacement gate. No unique/additive causal contribution percentages are inferred.

## Integrity and scope

- Development reuses examined queries; the new100+100 query contexts/targets exclude every prior dataset selection. Same checkpoints/time frame; histories/endpoints can still overlap. This is new-query replication, not new-model, future-time or TGNN-wide generalization.
- Two fixed-clock contexts use the prior all-cell-retained targeted panel, excluding A/X. This is not full historical-stream prevalence, and readout pairs can share event IDs across queries.
- All focal packets, features, predictions and thresholds for BOTH new datasets were globally locked before ANY new route outcomes. The two smoke queries per dataset remain in the complete100 and repeat exactly.
- Same unmasked computation within each context, all8 exact projection subsets, physical-p/complement scores, frozen/native endpoint identities, and native hooks on first3 predetermined readouts/context are checked. Empty/padded and inactive paths are tested. Numeric bounds stayed <=1e-6 for unmasked identities, <=1e-5 otherwise.
- Native hooks additionally verify the first qualified readout per new qualifying query after label inspection; this extra validation does not alter any case, route, label, threshold or rate. It is explicitly post-result implementation validation.
- All64 development regression checks and all67 checks before new-query execution pass. Four development and four new-query smoke cases repeat. Independent scripts audit raw effect algebra, packet identities, focal selection, exclusions, classifiers, predictions, query-cluster bootstrap, AUC via rank statistics, Brier gains, hashes/archives and global lock order.
- These are conditional computational activation interventions using native unmasked/masked local states. Hybrids may be off-manifold. They do not prove a naturally reachable graph intervention, a unique necessary cause, or that historical reuse is the only source of contextual influence.
- The established cancellation principle and ordinary nonlinear/contextual aggregation remain relevant prior explanations. No literature-complete, novel-law, new-explainer, temporal-specificity or SOTA claim is made. The simple positive overlap condition remains a separate falsifiable hypothesis.

| New set | Maximum numeric errors | Additional positive native validations |
|---|---|---:|
| Wikipedia | `{"frozen_replay": 0.0, "full_native": 3.814697265625e-06, "native_clamps": 1.9073486328125e-06, "unmasked_identity": 0.0}` | 95 queries; max error 1.91e-06 |
| Reddit | `{"frozen_replay": 0.0, "full_native": 3.159046173095703e-06, "native_clamps": 1.6689300537109375e-06, "unmasked_identity": 0.0}` | 76 queries; max error 1.91e-06 |

## Artifacts

- [Frozen protocol](PREREG_TGAT_EXACT_CANCELLATION.md), [idea card](runs/tgat_exact_cancellation/idea_card.md), [variant spec](runs/tgat_exact_cancellation/variant_spec.json)
- [Development analysis](results/tgat_exact_cancellation_analysis.json), [development audit](results/tgat_exact_cancellation_audit.json)
- [Frozen classifiers](results/tgat_cancellation_condition_models.json), [global prediction lock](results/tgat_cancellation_condition_lock.json)
- [New-query analysis](results/tgat_cancellation_condition_analysis.json), [new-query audit](results/tgat_cancellation_condition_audit.json), [additional native checks](results/tgat_cancellation_positive_validation.json)
- [Exact cancellation figure](TGAT_EXACT_CANCELLATION.png), [fixed condition figure](TGAT_CANCELLATION_CONDITION.png); PDF copies have identical stems.
- [Development commands](runs/tgat_exact_cancellation/command.sh), [new-query commands](runs/tgat_exact_cancellation/fresh_command.sh), [postprocessing](runs/tgat_exact_cancellation/postprocess.sh), [job accounting](runs/tgat_exact_cancellation/job_accounting.txt)
- Four single-thread jobs completed:26354/26355 development2:44/3:01;26356/26357 new-query7:18/7:46 including selection and global-lock waiting. Peak RSS<=2.12GiB. No failed scientific runs, vendor edits or TGAT training; only the declared small logistic diagnostics were fitted.
- Per-dataset raw plans, features, selections, source archives, eight-way/physical outcomes, native profiles, progress files, environment and Slurm logs in results/ and runs/tgat_exact_cancellation/. Earlier scientific artifacts preserved.
