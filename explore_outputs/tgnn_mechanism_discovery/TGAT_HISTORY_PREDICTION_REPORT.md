# TGAT: can historical-message contrast predict crossing effects?

2026-10-14. Prospective candidate test on Wikipedia and Reddit, 100 new query contexts each.

**The preselected historical-message contrast passes the two-dataset prediction gate.**
This tests one property. It neither establishes nor rules out a mechanism involving historical organization.

**Interpretation:** history contrast is a prospective predictor, but its special explanatory value is unproven. Full-token replacement contrast also predicts well (rho 0.4941 / 0.4841). Adding history to the event/time/attention regression has MAE-improvement intervals spanning zero on both datasets. The current evidence remains compatible with generic message replacement and contextual aggregation.

## What was predicted

Before crossing, measure how different the incoming and departing events' lower-layer histories are after the top Value projection. Weight that difference by the departing event's current per-head attention, then divide by the total norm of the outside window's attention-weighted full messages. The fixed directional hypothesis was: larger contrast predicts stronger reorganization.

The incoming event's history is computed at its outside timestamp, with the outside sampler. Features use no inside forward, deletion effect, crossing logit difference, gradient, or held-out label. The feature is a learned message contrast; it does not isolate edge–time pairing or another specific organization of history.

Primary outcome: full-receptive-field **nonboundary**, **no-backfill** deletion-profile NL1 crossing distance minus the larger of the two equal-amplitude time-control distances. The panel is the uncapped union of four baseline receptive fields, excluding the entering and departing events. All effects use baseline logit minus masked logit.

## Prospective result

| New cases | History-score Spearman rho [95% bootstrap CI] | Low-score / high-score outcome median | High-minus-low median [95% CI] | Gate |
|---|---:|---:|---:|---|
| Wikipedia, n=100 | 0.5206 [0.3497, 0.6655] | 0.0762 / 0.1970 | 0.1208 [0.0514, 0.1595] | Pass |
| Reddit, n=100 | 0.4160 [0.2245, 0.5862] | 0.1096 / 0.1773 | 0.0677 [0.0239, 0.1240] | Pass |

Low/high membership uses the old dataset's 1/3 and 2/3 score quantiles, frozen before new outcomes. It is not defined by sorting the new outcomes or by tuning cutoffs. The gate required rho >= .30, a positive lower correlation bound, and a positive lower high-minus-low bound on **both** datasets. This is an exploratory research continuation criterion, not proof of a universal law.

| New cases | Low / middle / high counts | All-case outcome median | Cases with outcome >= .10 | Full panel size range |
|---|---:|---:|---:|---:|
| Wikipedia | 34 / 35 / 31 | 0.1338 | 67/100 | 22–161 |
| Reddit | 30 / 32 / 38 | 0.1380 | 76/100 | 53–213 |

## Comparison with simpler replacement information

All component contrasts share the same denominator and departing-attention weighting. The full-token comparator sums the projected history, edge and time delta **vectors before taking their norm**, retaining cancellation.

| Pre-crossing score | Wikipedia rho [95% CI] | Reddit rho [95% CI] |
|---|---:|---:|
| Historical-message contrast (primary) | 0.5206 [0.3497, 0.6655] | 0.4160 [0.2245, 0.5862] |
| Raw event-feature contrast | 0.4152 [0.2358, 0.5673] | 0.5059 [0.3270, 0.6589] |
| Root-lag encoding contrast | 0.2643 [0.0574, 0.4494] | 0.3679 [0.1646, 0.5442] |
| Full-token contrast | 0.4941 [0.3096, 0.6491] | 0.4841 [0.2976, 0.6422] |
| Departing attention mass | 0.3680 [0.1729, 0.5438] | 0.4040 [0.2057, 0.5768] |

Two ridge predictors were fit only on the **old Wikipedia 100** and frozen before the new outcomes: event-feature contrast + lag contrast + departing attention, and the same inputs plus history contrast. Alpha=1; log1p inputs, training-only standardization, unpenalized intercept, no hyperparameter selection or prediction clipping. The identical coefficients transfer to new Reddit cases.

| Held-out dataset | Constant old-Wikipedia median MAE | Without history MAE | With history MAE | MAE improvement from adding history [95% paired CI] |
|---|---:|---:|---:|---:|
| Wikipedia | 0.0901 | 0.0815 | 0.0791 | 0.0023 [-0.0023, 0.0068] |
| Reddit | 0.0744 | 0.0635 | 0.0635 | -0.0000 [-0.0045, 0.0045] |

Positive MAE improvement favors adding history. Association or improved prediction alone would not establish a distinctive temporal mechanism; a generic message replacement could produce it. There is no history intervention in this experiment.

## Sensitivity and development data

| Correlation with history score | Wikipedia rho [95% CI] | Reddit rho [95% CI] |
|---|---:|---:|
| Raw L1 crossing-minus-control excess | 0.5564 [0.3934, 0.6831] | 0.3955 [0.1967, 0.5722] |
| Intersection-retained NL1 excess | 0.5045 [0.3310, 0.6492] | 0.4054 [0.2149, 0.5756] |

Intersection-retained means events present in both crossing receptive fields, excluding the boundary pair. This sensitivity keeps a narrower panel; it does not require unchanged occurrence paths. Empty or small panels are kept. NL1 is a distance, not a percentage of causal contribution.

| Previously examined development data | History rho | Full-token rho |
|---|---:|---:|
| Wikipedia, old n=100 | 0.5225 | 0.5573 |
| Reddit, old n=100 | 0.5087 | 0.5386 |

Development outcomes were extensively inspected in earlier work and reused without recomputing labels. These correlations are descriptive; they did not trigger feature selection, sign reversal or tuning. One candidate score and one fixed positive direction were chosen before extracting its features.

## Selection, checks, and limits

- Wikipedia: new 100 contexts exclude 218 old context nodes and 249 target IDs from every prior dataset-specific selection manifest. Overlap with prior case artifacts was also checked (36 files). Maximum native/recorder error: 0; minimum full-panel profile L1 norm: 0.760637.
- Reddit: new 100 contexts exclude 100 old context nodes and 100 target IDs from every prior dataset-specific selection manifest. Overlap with prior case artifacts was also checked (15 files). Maximum native/recorder error: 0; minimum full-panel profile L1 norm: 2.56262.
- Same original hash priority, positive-event query frame (last 15%), structure-only admissibility, recent K=10, two-layer model and original checkpoint per dataset. All new contexts remain in the final results; none were replaced after outcomes.
- Both datasets' 200 new-case feature rows and predictions were locked before any new deletion outcomes. Lock hashes, archived source hashes, file ordering, train-only fitting, feature arithmetic, uncapped panels, equal retiming steps, one-local-root-swap, raw profile distances and bootstrap arithmetic were independently checked.
- Two smoke cases per dataset exactly repeat in the final 100. All 41 regression checks passed. No TGAT training or vendor edits; only the two small statistical regressions were fit.
- Slurm 26002 COMPLETED, exit 0, elapsed 19:29, one CPU requested / one compute thread, peak batch RSS 2.07 GiB; no GPU. Source/input hashes match after the run.
- The audit is an independent arithmetic script in this repository, not a third-party reproduction. Case bootstrap intervals are descriptive; shared historical events/endpoints can induce dependence.
- These are unseen query contexts on already used datasets/checkpoints, not new model seeds, architectures, training nodes, datasets, or a future time period. Count, overlap, and higher-order temporal organization are not independently controlled.
- Passing would nominate a predictor for a subsequent controlled intervention; failing rejects this chosen proxy as a replicated predictor at the stated gate. Neither outcome identifies a unique natural mechanism or proves novelty.

## Artifacts and reproduction

- [Frozen protocol](PREREG_TGAT_HISTORY_PREDICTION.md)
- [Prediction lock](results/tgat_history_prediction_lock.json)
- [Analysis](results/tgat_history_prediction_analysis.json) and [independent audit](results/tgat_history_prediction_audit.json)
- [All-case scatter plots](TGAT_HISTORY_PREDICTION.png), [PDF](TGAT_HISTORY_PREDICTION.pdf)
- [Commands](runs/tgat_history_prediction/command.sh), [audit source](runs/tgat_history_prediction/audit.py), environment/tests/Slurm logs in the same directory.
- Per-dataset `results/*_history_prediction_{selection,features,smoke2,holdout100}.json`; feature files include source archives and asset/input hashes. Runner: `src/sampling_cliff/history_prediction.py`.

The prediction lock intentionally refuses overwrite. Reproduction should use an isolated output copy/worktree while preserving the frozen selection and protocol.
