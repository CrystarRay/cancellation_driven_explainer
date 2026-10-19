# Counterfactual event-selection pilot — comparison roster

**2026-10-18 execution update:** the researcher selected the copied QIEA native
framework and deletion only. The migration pilot is implemented in
[qiea_native/README.md](qiea_native/README.md). Native QIEA, GreeDy, Random, Ours
and the explicitly adapted CoDy connector have now been run on the fixed ten
targets. See the [run report](runs/qiea_native_deletion_pilot10_v2/REPORT.md).
The original scope discussion below is retained as history; TGNNSHAP(Event)'s
QIEA connector remains outstanding. Do not reuse old DyGLib scores here.

Updated 2026-10-18 after the researcher explicitly added CoDy.
Status: comparison scope recorded; the new common-protocol runs have NOT run.
This is not a completed preregistration: the numerical budget, native host,
CoDy selection policy and target manifest must be frozen before measurement.
The previous absolute-logit pilot remains historical evidence only.

| Method | Intended implementation | Current status for this protocol |
|---|---|---|
| Random | Random event deletion under the common budget | Pending |
| GreeDy | QIEA-TGX repository's greedy baseline | Pending |
| QIEA-TGX | Official counterfactual branch | Pending; previous host run was factual |
| CoDy | Official search with a verified model connector | Required baseline; connector and budget alignment pending |
| TGNNSHAP(Event) | Official event attribution, evaluated by deletion | Pending under the new common protocol |
| Ours | Joint-effect selection with a directional deletion objective | Pending; frozen v1 maximizes absolute logit change |

## Shared evaluation

Start with ten prospectively fixed targets on one compatible pretrained model;
do not train a new backbone or expand to a full benchmark for this pilot.
Previously inspected targets may support debugging, not blind validation.
Use a common candidate history, intervention semantics and deletion budget.
For original predicted class y and link probability p, report mean
`100 * (2*y - 1) * (p_full - p_deleted)` in probability percentage points.
Do not take absolute values or clamp negative scores. Correctly predicted target
selection, if following QIEA's protocol, must be established before explanations.
The user-facing table can contain fidelity only; retain actual deletion counts,
query counts, prediction flips, failures and per-target outputs in the audit.
Do not relabel this adapted common benchmark as reproduction of a paper table.

## CoDy source audit and integration requirements

Official repository: https://github.com/daniel-gomm/CoDy
Pinned local commit: `0a004c2ad171b7ded59751c2179b64bf7738693a`.
Tracked source was clean during this audit. The existing official CLI launcher
is not a verified common-backbone connector or a completed baseline run.

- `cody/explainer/base.py`: counterfactual success tests a change in logit sign;
  prediction delta is directional relative to the original prediction.
- `cody/explainer/cody.py`: searches deletion sets, favors smaller successful
  sets, and returns its best non-counterfactual state if no flip was found.
  Its public `explain(event_id)` has no external fixed deletion-budget argument;
  candidate count and search steps are not deletion-count limits.
- `cody/implementations/tgat.py`: the native TGAT wrapper rebuilds the neighbor
  finder after dropping events. This is not equivalent by assumption to the
  former DyGLib zero-mask evaluator, and its checkpoint architecture differs.
- The README documents random, temporal, spatio-temporal and local-gradient
  policies and a `TGNNWrapper` extension interface. Freeze the chosen policy
  before pilot outcomes; do not select the winning policy after inspecting them.

Preserve official search when adding the model connector and test full and
perturbed predictions against the selected native backbone. Resolve a common
deletion-cap protocol before running: do not truncate or pad CoDy outputs after
search, omit over-budget cases, or silently modify its search and call it native.
Any bounded-search adaptation must be named and documented explicitly. If exact
native behavior cannot enter that budget protocol, report its native result in
a separate panel with its actual size rather than merge incomparable scores.

This update adds CoDy to the required roster; it does not report execution,
performance, a successful integration, or superiority over any method.
