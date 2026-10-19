# Cancellation and context sensitivity: one prospective diagnostic experiment

Status: candidate-only; authorized by the user's OK on 2026-10-18.
Anchor: existing frozen two-layer TGAT, K=10, Wikipedia and Reddit, config and
assets in this repository; prior exact physical-path cancellation experiments.
Branch: exp/cancellation-context-diagnostic-v1. No TGAT training or vendor edits.

## Question and scope

Does baseline opposing-path cancellation add predictive value for changes in an
event's deletion effect after another history event is masked, beyond net effect,
path magnitude and simple structural/confidence controls? Cancellation is not
assumed harmful. The endpoint is model influence sensitivity, not accuracy,
label-preserving robustness, counterfactual fidelity, or real-world causality.
This is a bounded candidate diagnostic, not a new validated SOTA method.

Use the original, unretimed history and native recent-K sampler. Masking filters
events AFTER recent-K selection, compacts surviving slots and does not backfill,
at every recursion depth. This is a computational history-mask intervention,
not literal removal from the historical stream with neighbor replenishment.
The previous forced gate/retiming outcomes are NOT this experiment's endpoint.

## Cohorts and budget (fixed before outcomes)

For each dataset, development uses the first 40 targets in the existing
`*_cancellation_condition_features.json`. Their previous results were examined;
they are development only. Confirmation uses 60 new boundary-eligible targets
using the existing hash-priority key, with its original seed 20261013,
last-15%-by-event-index sampling frame, one target per context node. Exclude all
previous mechanism selection/plan targets and context nodes, plus the prior
QIEA cross-model target manifests and combination targets where available.
Apply these exclusions BEFORE choosing one eligible endpoint side per target;
then retain the minimum-hash target for each remaining context. This endpoint
availability amendment was made before any new model-score computation: the
original selector's prechosen-side representatives were exhausted (job 26599),
whereas a structural-only inventory of both sides found unused contexts. The
failed original protocol and code remain in attempt0/. No outcome motivated
this amendment; both confirmation datasets still exclude all previously recorded contexts.
Freeze all target IDs before measuring cancellation or new outcomes. This is
query/context-node-disjoint from the recorded cohorts, not endpoint/history-
disjoint, a new checkpoint, or independently certified temporal generalization.

Each query: hash-rank unique nonzero ORIGINAL root events using seed 20261018,
select the first 3 as independent one-event context masks. Fewer than 3 use all;
zero makes the query ineligible and remains reported, without replacement.
Select at most 12 other history events with >=2 physical lower-history routes,
using hash priority independent of contributions. Context-mask events cannot be
the studied event. Empty panels are reported and never replaced. At least 30
eligible confirmation queries per dataset are required for a success claim.

The physical focal route is the baseline packet with greatest local deletion-
response norm (ties group then row); its neighbor K and V move together. No
focal route selection uses readout sign, context outcomes or response magnitude
at the output. All predictions are produced and locked globally for BOTH datasets
before ANY confirmation context outcomes. Maximum 200 selected queries, 2400
studied event/query pairs, 7200 context/event perturbation pairs, excluding two
development smoke queries per dataset and deterministic audit replay.

## Measurements

Let D(B,H)=logit(H)-logit(H masked B). For each preselected C != B,
Y_C=abs(D(B,H masked C)-D(B,H)). Primary Y is the mean over the up-to-three C's.
All endpoint scores are native full-model forwards. B remains available in the
history; if its computation disappears after C masking, that zero effect is
retained. No clipping, filtering by outcome, sign-flip thresholds, or favorable
replacement. Prediction error is in squared logit-change units; it is not a
percentage fidelity score.

Baseline route interventions follow the prior exact implementation. d0 is B's
deletion effect with all lower responses blocked; dp/dc allow the focal packet
or its complement; da is complete deletion. ep=dp-d0, ec=dc-d0, ea=da-d0,
J=ea-ep-ec. Budget S=abs(ep)+abs(ec). Opposed=1[ep*ec<0]. The primary mechanism
feature is R=Opposed*max(0,max(abs(ep),abs(ec))-abs(ea))/max(S,1e-12).
R measures released indirect magnitude when one opposing group is blocked.
Its direction is frozen: larger R is hypothesized to predict greater Y.
Also retain the prior .01-logit qualified cancellation indicator descriptively.

Simple controls: signed and absolute da; baseline signed logit and confidence
abs(p-.5); log1p event age; log1p receptive-field size, physical path count and
historical endpoint-pair frequency; log1p local response L2 norm.
Strength controls additionally contain abs(d0), S, max(abs(ep),abs(ec)), abs(J).
Mechanism augmentation adds Opposed and R to the strength controls. Inputs use
only baseline H. The net-effect and strength comparison is essential: a gain
over net deletion alone cannot establish cancellation-specific value. R is a
derived finite-intervention statistic, not a claim of fundamentally new input
information or a unique causal mechanism.

## Fixed prediction and assessment

Fit independently per dataset, using ALL eligible development rows with total
sample weight one per query. No hyperparameter search or confirmation tuning.
Two fixed predictor families: StandardScaler + Ridge(alpha=10); ExtraTrees
(256 trees, max_depth=6, min_samples_leaf=10, max_features=1.0, seed=20261018,
n_jobs=1). Compare simple, strength, and strength+mechanism for BOTH families.
All Y predictions are clipped below at zero, identically for all models.
Report query-weighted MSE (primary), MAE, and the constant development-mean
predictor. Bootstrap 10,000 paired resamples of QUERY clusters, seed=20261018.

Positive-direction check: fit a separate fixed ExtraTrees predictor of R from
strength controls on development. On confirmation, report the query-weighted
mean of (R-predicted R)*(Y-strength-predicted Y) and its paired query-bootstrap
95% CI. This is an observational conditional-association diagnostic under the
chosen regressors, not a causal treatment effect; report residual R variation.

Success requires >=30 eligible confirmation queries per dataset, positive lower
95% CI of strength-minus-augmented MSE for BOTH predictor families on BOTH
datasets, AND positive lower CI for the direction check on BOTH datasets.
Failure/inconclusiveness is retained; no alternate sign, endpoint, cohort or
model is substituted to rescue the claim. Secondary summaries are descriptive.
No further candidate tuning in this experiment, even if the gate fails.

## Integrity

Record code/config/asset hashes, git anchor, environment, commands and runtimes.
Before full execution smoke-test two predetermined DEVELOPMENT queries per
dataset. Require original native vs empty-wrapper identity <=1e-6, full route
recomposition vs native B-mask <=1e-5, and native hooked partial-route checks
on the first selected event per query <=1e-5. Masking the target event itself
must have no effect (strict-past leakage control). Native endpoint replay on
the first two confirmation queries per dataset and independent raw-statistic,
prediction, split and hash audits are required. Technical failures are archived;
outcomes never determine case replacement or numerical tolerance changes.

Output only under this directory. Preserve all historical sources and results.
No external messages, publication, new training or broad explainer comparison.
