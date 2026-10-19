# Cancellation context diagnostic v1

Predeclared replicated diagnostic-value gate: **NOT MET**.

Frozen two-layer TGAT, K=10, original unretimed histories. Three preselected
one-event context masks per query; masks filter after recent-K, no backfill.
Endpoint: mean absolute change in an event's logit deletion effect.
This is model influence sensitivity, not prediction error, fidelity or label-preserving robustness.

40 previously examined targets for development and 60 new targets for confirmation per dataset.
All targets, source and diagnostic predictions locked before confirmation outcomes.
No hyperparameter tuning, target replacement, new TGAT training or SOTA claim.

| Dataset | Eligible queries / pairs | Predictor | Strength MSE | + Cancellation MSE | Reduction % | Paired MSE improvement 95% CI |
|---|---:|---|---:|---:|---:|---|
| wikipedia | 60 / 717 | ridge | 0.001132 | 0.001132 | -0.04 | [-0.000022, 0.000025] |
| wikipedia | 60 / 717 | trees | 0.001127 | 0.001132 | -0.41 | [-0.000023, 0.000013] |
| reddit | 59 / 666 | ridge | 0.000863 | 0.000859 | 0.54 | [-0.000006, 0.000017] |
| reddit | 59 / 666 | trees | 0.000976 | 0.000978 | -0.22 | [-0.000015, 0.000010] |

Positive-direction check uses held-out residual association after development-fitted strength controls.

- wikipedia: residual product mean 0.000063, 95% CI [-0.0003297538768471007, 0.0004701339933270183]; dataset gate False.
- reddit: residual product mean 0.000360, 95% CI [1.0848442683201522e-07, 0.0007600192911399633]; dataset gate False.

All predictor scores (including simple and constant controls):

| Dataset | Predictor | Query-weighted MSE | Query-weighted MAE |
|---|---|---:|---:|
| wikipedia | constant | 0.001974 | 0.030791 |
| wikipedia | ridge_augmented | 0.001132 | 0.018574 |
| wikipedia | ridge_simple | 0.001205 | 0.019562 |
| wikipedia | ridge_strength | 0.001132 | 0.018223 |
| wikipedia | trees_augmented | 0.001132 | 0.018273 |
| wikipedia | trees_simple | 0.001278 | 0.019519 |
| wikipedia | trees_strength | 0.001127 | 0.018173 |
| reddit | constant | 0.001565 | 0.023508 |
| reddit | ridge_augmented | 0.000859 | 0.017194 |
| reddit | ridge_simple | 0.000922 | 0.017959 |
| reddit | ridge_strength | 0.000863 | 0.017150 |
| reddit | trees_augmented | 0.000978 | 0.016760 |
| reddit | trees_simple | 0.001104 | 0.018574 |
| reddit | trees_strength | 0.000976 | 0.016731 |

## Integrity and limits

- Original selection failed before any new score: its previously chosen endpoint representatives were exhausted. A structural-only inventory applied recorded target/context exclusions before endpoint choice and found 62 unused Wikipedia / 3,756 unused Reddit contexts. First 60 by frozen hash priority were selected. This pre-outcome sampling-frame amendment, old code/protocol and failure are preserved in PROTOCOL.md and attempt0/.
- Wikipedia has 60 eligible confirmation queries and Reddit 59 of 60. The remaining Reddit query has no eligible multi-path event and was retained without replacement. Totals: 1,383 confirmation event/query pairs and 4,149 context/event perturbation pairs. Rare remaining Wikipedia contexts may differ from development; no broad population-prevalence inference is justified.
- Independent audit PASS: hashes, query/context exclusions, baseline-only features, fixed perturbations, raw endpoint algebra, predictions, bootstrap, smoke repeats and native replay.
- Supplemental audit found no target overlap with nested signed-pair manifests and no target/context overlap with the older TGN selection manifests. The signed-pair manifests have no context-node field; their context overlap is not independently certified. See supplementary_exclusions.json.
- The unit of resampling is a query. Histories and endpoints can overlap; confidence intervals do not establish graph-independent or new-model generalization.
- Eligibility requires repeated physical history routes. This is conditional on a boundary-eligible, context-diverse sampling frame, not all historical events.
- Physical route interventions may be off-manifold. Their statistics are predictors; this experiment does not establish cancellation causes instability.
- The release feature is derived from finite interventions. Gains, if any, are incremental predictive utility relative to specified controls/models, not a fundamentally new source of information.
- Protocol fixed both predictor families, both datasets and positive direction; one favorable mean cannot replace the predeclared gate.
- Read PROTOCOL.md, source_lock.json, prediction_lock.json, audit.json, analysis.json and per-dataset raw files for reproduction.

The result does not establish incremental predictive value for the chosen
cancellation features beyond the strength controls. All four paired MSE-gain
intervals include zero, and three point estimates are negative. The weak positive
Reddit residual-direction interval does not override the failed MSE comparisons
or the null Wikipedia direction result. This is absence of support in this
bounded design, not proof of zero utility for every possible cancellation measure.

Completed job 26601: 3m01s, peak recorded RSS about 1.99 GiB. Structural inventory
26600: 1m11s. Initial selection failure 26599: 18s. No active jobs or model training.
Run sequence: structural-only inventory.py, then run.sh; the latter records
environment, prepares cohorts, smoke-checks, freezes source/assets, extracts
baseline features, evaluates development, fits and globally locks predictions,
evaluates confirmation, audits and reports. Outputs refuse overwrite.
