# TGAT historical-message contrast: prospective prediction test

2026-10-14. Bounded TGAT-only follow-up authorized in conversation. Candidate
prediction evidence, not a novelty claim or causal mechanism proof. Frozen
anchor: commit 54b6353, current archived TGAT Why instrumentation, existing
Wikipedia/Reddit two-layer checkpoints, recent K=10. No training or model edits.

## Hypothesis fixed before extracting predictor features

Incoming and departing events can carry different lower-layer histories. A
larger **attention-weighted historical-message contrast** measured before the
crossing predicts larger nonboundary deletion-profile reorganization.

Let A be the departing event, X the incoming event, and alpha the observed
top-layer attention in crossing_outside. Compute X's lower-layer embedding at
its crossing_outside timestamp using only that outside finder; X need not be
admitted to the root window to compute its own past. A and the root-window
embeddings are taken from the native outside forward. All representations are
strictly causal at their respective cutoffs. No inside forward, deletion,
prediction difference, gradient, or outcome enters the feature extraction.

Split the top Value projection into its three linear input blocks: historical
representation H, raw edge E, root lag T. For each block c form the vector
`d_c = concat_heads(alpha_A,h * (V_c(X)_h - V_c(A)_h))`.
Use the shared scale
`S = sum_j ||concat_heads(alpha_j,h * V_full(j)_h)||_2` over the outside window.
The primary score is `||d_H||_2 / max(S, 1e-12)`; the edge, time and full-token
comparison scores use `||d_E||`, `||d_T||`, and `||d_H+d_E+d_T||` with the SAME S.
Save projected delta vectors and per-slot scale terms to audit these formulas.
This score is a first-order pre-crossing proxy, not an exact output prediction.
It measures learned history contrast, not a pure temporal-organization statistic.

## Discovery anchor and genuinely new cases

Existing 100 cases per dataset are development data; their outcomes have been
examined extensively. Reuse their full-panel fixed-window nonboundary excess
as development labels and extract features without changing their selection.

For each dataset, rerun the existing structure-only SHA256 selection over the
same last-15% frame, same seed and admission rules. Exclude context nodes AND
target IDs in every pre-existing dataset-specific `*_selection.json` manifest.
Take the next 100 eligible contexts in the original hash order. Freeze the full
probe manifest before computing their features or outcomes. Shared historical
events/endpoints may remain; these are new query contexts on the same frozen
checkpoint/data, not independent datasets or held-out training nodes.

First extract ALL old and new features, then save a prediction lock containing
all holdout scores, predictions, train coefficients and feature-group cutoffs.
Only after that lock exists may new deletion outcomes be computed. Smoke two
new cases per dataset AFTER locking; keep them in the final 100 and verify exact
repeat. Smoke is for implementation identity, not candidate selection.

## Predictions, comparisons and gates

Primary prediction has a fixed positive direction: historical contrast should
rank stronger excess higher. No feature search or orientation flip after results.
For each dataset, report Spearman correlation and paired-case bootstrap 95% CI
(10,000 resamples), and the median outcome difference between scores above the
old-data 2/3 quantile and below its 1/3 quantile, using thresholds frozen before
new outcomes. Keep empty groups/null/negative results; no replacement.

A **replicated predictive candidate** requires, on BOTH new 100-case sets,
Spearman rho >= .30 with 95% lower bound > 0 AND a positive high-minus-low
median difference with 95% lower bound > 0. This is a research continuation gate,
not a universal significance or importance threshold. No multiplicity-adjusted
discovery claim. A failure is reported as a failure of this prechosen property.

Comparison scores: raw-edge, lag-encoding and full-token contrasts, plus mean
departing-event attention. Also predefine two ridge regressions (alpha=1,
intercept unpenalized, log1p contrast inputs standardized on training data):
baseline=[edge contrast,time contrast,departing attention]; augmented=baseline+
history contrast. Fit ONLY old Wikipedia outcomes and transfer the frozen rule
to both new sets; old Reddit is descriptive. Compare held-out MAE to each other
and to constant old-Wikipedia median. Report paired MAE-difference bootstrap
intervals; no tuning, model selection or claim of incremental value without
support. The full-token score is a demanding generic replacement comparator;
correlation alone cannot establish boundary-specific historical organization.

## Outcome and validity

Primary Y remains `NL1_cross - max(NL1_out_control, NL1_in_control)` on the union
of all four baseline TGAT receptive fields, excluding A and X; no event cap.
Deletion is mask-after-K, no backfill, at every sampled context. Same event
panel and order for all four conditions. Preserve the two equal-amplitude time
controls. Report raw L1 excess as a companion, minimum profile norms, and the
intersection-retained panel as sensitivity. Do not interpret NL1 as a causal
contribution percentage. The full nonboundary panel need not retain every event
in both fields, so distinguish the intersection sensitivity explicitly.

Require native-vs-recorder identity <=1e-7, outside-feature extraction to restore
the finder, exact sampler membership/trace control gates, and exact smoke/full
repeat. Archive source/protocol/configs, hashes for all assets and development
inputs, environment, commands, raw scores/predictions/profiles and selection.
Budget: one CPU, no GPU/training, at most 60 minutes for the bounded job. Stop
without expanding features if the gate fails. A successful predictor would
motivate a separate history intervention; it would not itself establish cause,
multilayer necessity, boundary specificity, or novelty.
