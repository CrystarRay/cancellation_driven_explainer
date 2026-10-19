# Can balanced reuse across prediction endpoints predict historical cancellation?

2026-10-15. One new candidate, authorized by the researcher's request to proceed
with the previously prioritized When question. Candidate-only, non-training.
Anchor: exp/sampling-cliff-pilot@54b635326c82fb6a4a5dc70fe52073c666aa0fe3 plus
the existing dirty source state and completed exact/channel/nonlinearity/geometry
artifacts. Work branch: exp/tgat-cancellation-when-balance. Archive actual source
bytes and hashes, since the commit alone does not contain the recent experiments.

## Hypothesis and one score

Greater BALANCE of reuse of B across the two endpoints of the target link predicts
qualified physical-history-path cancellation, in the original nonlinear TGAT.
For the OLD context's physical packets containing B, count n0 and n1 on the two
target endpoints, counting each physical packet once (never K and V separately).
Score s = 2*min(n0,n1)/(n0+n1), or zero for no packets. Direction is POSITIVE.
Fixed groups: low s<0.5, high s>=0.5. Thus high means each endpoint carries at
least one quarter of the physical reuse. No threshold fitting or sign reversal.

Motivation: the geometry experiment shows role-dependent effective readouts can
oppose even for equal history-change directions. Endpoint balance is an observable
structural proxy for exposure to different readout roles. It does NOT assert that
endpoint roles always have opposite readouts. This is one falsifiable next step,
not a claim derived mathematically from the previous experiment. It does not use
the B-dependent readout vectors or their projections to predict their own signs.

Score uses only pre-deletion sampled membership and endpoint identity. The FULL
procedure remains model-assisted: the existing eligible set and stable focal p
use local first-layer deletion norms, and the fitted controls use local change
budgets. No full masked-query score, gradient, p/c effect or label enters features.
This is not a raw-history-only end-to-end predictor or a causal condition test.

## Frozen setting, labels and development

Original Wikipedia/Reddit frozen two-layer TGAT checkpoints, recent K=10, zero
node features, dropout zero, CPU, exact no-backfill masks. Preserve existing
structure-admissible positive-event queries in the last15% and the targeted
retained-event panel produced by plan_gate_case. This panel is not the full
receptive field. Existing focal p selection, local change budgets and .01 logit
qualification thresholds stay unchanged; reuse exact_cancellation.plan_case and
evaluate_case, and independently verify its arithmetic.

Primary label is original nonlinear OLD-context physical.qualified: >=2 physical
packets, stable p; ep/ec opposite and both abs>=.01; recursive blocking gain
max(abs(ep),abs(ec))-abs(ea)>=.01; complete-effect blocking gain
max(abs(dp),abs(dc))-abs(da)>=.01. Both gains are required. New context is retained
as a secondary context-modulation check, not a way to rescue the primary result.

Development: the original exact-cancellation100 queries per dataset, extensively
examined before this hypothesis. Do not use geometry/channel replication as new
validation. Fit only TWO diagnostic logistic regressions on pooled development:
four original controls versus those controls plus s. Controls: log1p path count,
log1p pair frequency, log1p normalized focal/complement local-change budget.
Equal total weight per nonempty query. Development-only weighted standardization,
L2=.01, unpenalized intercept, 2000 full-batch gradient steps of .1, no tuning,
no feature search. TGAT weights stay frozen. Fit even if the coefficient is
negative, and retain its failure; new-query test is not contingent on a favorable
development association. No parameter/threshold changes after development.

## New queries and ordering

Select next100 previously unused context nodes AND target event IDs per dataset
using the original SHA256 priority/one-side-per-target/one-query-per-context
rule. Exclude all previous selections, their excluded IDs, and query-bearing
feature/plan/outcome artifacts. Save exact inventory hashes and excluded IDs.
No score quotas, outcome selection, replacement, adaptive candidate or subgroup.
Keep ineligible and empty-panel-eligible cases in coverage; panel itself must be
nonempty under the established planner, otherwise fail rather than replace.

Fit models before new features. Prepare BOTH datasets' new plans, memberships,
scores, predictions and fixed groups. Then create one global immutable prediction
lock before ANY new full-query masked or route outcomes, including smoke.
Two fixed first-query smoke cases per dataset remain in final100 and must repeat
exactly. Never overwrite scientific artifacts. Refuse changed locked inputs.

## Evaluation and frozen gates

Report all-event/eligible-event/query coverage, raw score values and ties,
qualified prevalence, pooled-event score AUROC with query-cluster bootstrap95% CI,
query-mean Brier for each frozen model and paired Brier improvement, score groups'
query-weighted rates and coverage, and fixed model coefficient. Correlations and
group differences are associations, not causal historical properties.

Primary positive-condition gate on BOTH datasets requires:
1. >=10 distinct queries with qualified OLD-context cancellation;
2. >=20 distinct eligible queries in each fixed score group;
3. positive raw-score AUROC>=.65 and its95% lower bound>.50;
4. adding balance improves query-mean Brier, paired95% lower bound>0;
5. fitted balance coefficient>0.
All conditions must hold. A negative-score AUC, a high group rate alone, a positive
development fit or model-only discrimination cannot rescue the gate. Bootstrap
10000 query resamples, seed20261015; shared historical events can still induce
cross-query dependence, so intervals describe the frozen query frame.

## Integrity, sources and budget

New module/tests/run scripts only; do not modify vendor or old implementations.
Record branch, dirty manifest, asset/config/source hashes, archived source bytes,
commands, environment, Slurm accounting, raw outputs, lock time and failures.
Independent audit: reconstruct packet counts from native unmasked memberships,
check old/new target/context disjointness, refit weighted models independently,
recompute qualification from raw d0/dp/dc/da, score AUC via rank arithmetic,
query-cluster bootstrap/Brier/gates, smoke repeat and native reconstruction.
Existing bounds: unmasked identity1e-6; native/clamped replay1e-5. No amendments
to scores, labels, thresholds, bounds or selection after outcomes.

Budget: two preparation jobs and two outcome jobs, each1 CPU thread, <=60min,
<=6GiB RAM/job, zero GPU. One analysis/audit pass; no training, sampler sweep,
architecture sweep, further property search or restart of failed temporal claims.

Source support: repo-local extracted geometry/exact reports; public primary
papers AtP* (https://arxiv.org/abs/2403.00745), IOI
(https://arxiv.org/abs/2211.00593), Copy Suppression
(https://aclanthology.org/2024.blackboxnlp-1.22/), feature-induced information flow
(https://arxiv.org/abs/2606.27201). Prior lookup in this conversation found close
cancellation precedents. This score's novelty and usefulness are unverified;
neither passing nor failing establishes temporal/TGAT specificity.
