# Exact cancellation of reused history: controlled deletion-path interventions

2026-10-15. Researcher explicitly approved the proposed cancellation study.
Anchor: exp/sampling-cliff-pilot@54b6353, original TGAT Wikipedia/Reddit weights,
archived gate-clock jobs26350–26353 and earlier path-direction sources. One
candidate; no training of TGAT, TGN work, vendor edits or novelty assertion.
This is a new hypothesis after the temporal-specific interaction gate failed;
it does not reopen that failed claim or its unused holdout.

## Scope and contexts

Development: previous100+100 gate-clock queries, already examined. Preserve
their fixed panels (2331/2189 retained readouts, excluding A/X) and old/new root
sample windows. Use TWO contexts at the SAME outside timestamp: old gate and
forced new gate. Native sampler everywhere else, same (node,cutoff) forced
consistently at every depth, strict visibility and no-backfill deletion. This
is ordinary same-pair neighbor admission, not a temporal-specific comparison.

Within each context, all interventions have the SAME unmasked computation and
logit. Intervene only on changes CAUSED BY deleting B. Across the two contexts,
unmasked predictions may differ; do not claim prediction stability.

## Two distinct notions of route

Projection routes: root historical state R (including Q/residual/merger),
neighbor historical input to Key K, and neighbor historical input to Value V.
Compute all8 subsets exactly using trained upper attention/decoder and locally
updated one-layer states. Keep direct top masking of B in EVERY subset.
Subset0 freezes all lower states during deletion; subset7 equals native full
masked inference. These are exact conditional activation interventions, NOT
Jacobian approximations. K/V share the same underlying lower history and are
not independent physical copies. Their opposition alone cannot prove reuse.

Physical history paths: each one-layer packet whose sampled event IDs contain
B, identified by endpoint and root/root-neighbor EVENT ID. Exclude a neighbor
packet whose own root event is B, because its whole top slot is directly masked.
Count root packets and surviving neighbor packets once; do not count K and V
as two physical paths. Retain zero-effect paths rather than filtering by labels.

Choose ONE focal physical path p before route outcomes, in the old context:
largest L2 norm of the local state difference caused by masking B. Only stable
packets are eligible: root-state packets or neighbors retained under both root
windows, excluding A/X. Deterministic ties by group then original row. This
uses a local lower-layer deletion, but no top masked logit, gradient or route
outcome. Lock p and keep the SAME semantic packet in the new context. Events
with <2 physical paths or no stable focal remain in coverage/negative records.

For each event evaluate exactly: (i) deletion change only through p, (ii) change
through every other physical packet, and (iii) all packets (native full). A
neighbor physical packet always changes K and V together; a root packet changes
the full root-state route. There is no outcome-based sweep for a better p.

Let d0 be the frozen/top-only signed deletion effect and d_p,d_other,d_all the
three exact effects. Define e_p=d_p−d0, e_other=d_other−d0, e_all=d_all−d0.
A qualified physical-path cancellation requires ALL:
- at least2 physical packets containing B;
- e_p and e_other have opposite signs and each absolute magnitude>=.01 logit;
- max(|e_p|,|e_other|)−|e_all|>=.01 (recursive blocking gain);
- max(|d_p|,|d_other|)−|d_all|>=.01 (complete-effect blocking gain).

Thus removing one of the two fixed route groups must increase B's TOTAL
influence as well as its recursive residual. Merely finding opposite gradient
terms, weaker joint output, or a change in the sign of a crossing difference
does not pass. Save all signed effects. Positive signed deletion change is
distinct from absolute importance; gains above explicitly use absolute values.

Record interaction J=e_all−e_p−e_other and its ratio to |e_p|+|e_other|. Tag
|J|<=.25*(|e_p|+|e_other|) as approximately additive, descriptively. Nonlinearity
is not hidden or forced into an additive attribution. Cancellation percentages
are conditional route effects, not unique natural causal contribution shares.

Separately apply identical effect criteria to the three FIXED projection
partitions R vs KV, K vs RV, V vs RK. Save all8 effects and all partitions;
projection cancellation cannot rescue a failed physical-reuse gate. Single-use
physical events are a descriptive architectural comparison only: physical
p-versus-complement cancellation is structurally impossible for them, so their
zero rate is NOT causal evidence that shared history uniquely causes the effect.

## Gates and context modulation

Primary causal-existence gate requires >=10 of100 distinct development
contexts with >=1 qualified OLD-context physical cancellation, on BOTH datasets.
Report query-weighted eligible-event rate and query-cluster bootstrap95% CI
(10,000 draws,seed20261015), plus all-event/all-query coverage. A stronger
prevalence descriptor additionally requires >=30 qualifying contexts and mean
within-query eligible-event rate>=.20 with95% lower bound>.10 on each set.
Do not call the existence gate a common/prevalent effect.

Context modulation tracks the same B and same p under fixed-clock admission.
Report old-qualified/new-unqualified releases, old-unqualified/new-qualified
onsets, gain changes and all cases. A continuation gate additionally requires
>=10 contexts per dataset with >=1 qualification transition AND absolute
recursive blocking-gain change>=.01. Keep cases where new context lacks a
complement or a qualifying event; no event/permutation replacement.

If either existence or modulation gate fails on either dataset, stop before
new-query outcomes and report that the stronger hypothesis failed this test.
Positive projection-only results are not a substitute.

## One fixed condition, conditional prospective stage

Hypothesis: greater overlap of the surrounding histories predicts cancellation.
For selected p's event-ID set excluding B, compute mean Jaccard similarity with
each other OLD-context physical packet's event-ID set excluding B; empty-union
similarity=0. This is a structural score, not a derivative or a route outcome.
Direction is fixed positive. Do not select another property if it fails.

Prepare this score, physical path count, pair interaction frequency, and local
state-change budgets BEFORE route outcomes. Pair frequency counts past stream
events with the same endpoints as B. Budget controls are L2 local-state change
norms for p and its complement, normalized by corresponding baseline state
norms, then log1p transformed. No top masked score/gradient enters predictors.

Only if the causal and modulation gates pass both sets, and each dataset's
development median score split has >=20 distinct eligible contexts on each
side, proceed. Fit two fixed case-weighted logistic diagnostics on pooled
development: baseline controls vs controls+overlap. L2=.01, standardized by
case-weighted development moments, intercept unpenalized, gradient descent
2000 iterations, step .1. No tuning/CV/feature selection. Weights within each
query sum to1. The TGAT weights remain frozen. State the classifier is fitted;
it is a diagnostic for incremental prediction, not a new explainer.

Select next100 contexts per dataset by original structure-only SHA256 priority,
excluding every previous dataset selection's contexts AND targets. Lock both
new selections, old-context features, focal paths, classifier predictions and
development split thresholds before ANY new route outcomes. No quotas based
on outcomes; preserve lack of eligible events and neutral cases.

Prospective condition gate on BOTH sets: reproduce causal-existence gate;
>=20 distinct eligible contexts per fixed score group; overlap AUROC>=.65
with query-bootstrap lower bound>.50; controls+overlap improves query-mean
Brier score with95% lower bound>0; fitted overlap coefficient positive.
Report AUC/calibration/group rates and failures separately. A successful
model-internal intervention does not prove this simple condition or novelty.

## Integrity, source support and budget

Repo-local extracted support: native TGAT concatenates the same lower state
into K/V and uses lower root state in Q/residual/merger. Previous all-route
forecasts outperformed Value-only; shared-history residuals were descriptively
larger, confounded by count/magnitude. Neither establishes exact cancellation.
No literature-complete or novel-law claim follows from this experiment.

New dedicated source/tests only; preserve old archived inputs. Per-cell
unmasked route identity<=1e-6; empty/all replay equals existing frozen/native
effects<=1e-5; actual native masked input-clamp hooks validate separate K/V and
physical-p/complement scores<=1e-5 on fixed first3 panel events per context.
Restore one route without altering the others; tests include opposing and
dominant-only analytic cases, absence/inactive paths, padding, native no-op
and stable event-ID alignment. No tolerance amendments after outcomes.

Two smoke queries per dataset remain in final100. Freeze panels/features/p
before exact route outcomes. Save raw8-way and physical effects, selection and
source/asset/protocol hashes, source archives, environment, commands, logs,
gate decisions, independent arithmetic audit and failed attempts. Use query
cluster uncertainty, not independent-event confidence intervals.

Budget: two single-compute-thread development jobs <=60min each; optional two
new-query jobs <=60min each. No GPU/training/sampler or architecture sweep.
