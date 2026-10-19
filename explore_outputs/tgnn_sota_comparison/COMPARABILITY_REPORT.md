# Comparability boundary

Update after Ours execution: the DyGLib port now exists and ten actual temporal
test targets have run successfully on a provisional first-epoch native checkpoint.
This supersedes the implementation-pending statements below, which describe the
initial framework stage. The full native training and final-checkpoint replay are
pending. No baseline scores exist. The new candidate changes six-event pair
selection to full-candidate greedy coalitions and uses the host absolute logit
objective. Its scores cannot be compared directly to the old probability gains.
Original native target selection had 7/10 actual training overlaps; a separately
predeclared temporal-test target manifest corrects eligibility for effect reporting.
Keep the original diagnostic run separate. The primary pilot result is a single
seed mean, not a five-seed table cell.

The main table is a single TGNNSHAP-host comparison, pending actual benchmark
runs. The host author supplied TempME/T-GNNExplainer/QIEA adaptations; disclose
this provenance. Separate official-native commands are available for CoDy,
TemGX and TempME. Their raw outputs must not be pooled with host outputs.

No new method scores exist. Synthetic random-weight tests are not performance
evidence. CoDy/TemGX have no verified common-host adapters. Ours has an interface
but no DyGLib implementation. The released TGAT six-event pair experiments use
different architecture, histories, interventions, objective and metrics.

The table exporter requires matching host, model configuration, checkpoint,
data hashes, targets, metric, native threshold index, baseline predictions,
complete target coverage and seeds 0..4. Per-method code and explainer assets
must match across seeds. Five seeds quantify explainer randomness on the same
checkpoint; they are not five independently trained backbones.

Native fidelity is absolute logit difference after removal, not directional
probability decrease. The native target selector is non-training labeled edges,
not necessarily strict temporal test-only data. SHAP generation uses author
default-value imputation, whereas the default evaluator zero-masks. Preserve
and report these native choices. The API bridge preserves SHAP's explicit
4400 budget and l1_reg=False; this engineering compatibility repair is not a
method contribution. TemGX's paper/README/code discrepancy remains recorded in
NATIVE_FIDELITY_COMPARISON.md.

## Ten-target comparison on the completed checkpoint

Completed checkpoint SHA256: 751e8f762d400273ee6a2bf129e39dbf9a372cbace7b7846654bf41efbd64776.
Ours and native TGNNSHAP match checkpoint, input hashes, original logits, seed 0,
ten fixed held-out targets, threshold index 20, and native evaluator settings.
Independent replay passes for both. Ours 8.8958124161 versus TGNNSHAP
3.2049521923 is a single-seed exploratory mean comparison, with no error bar
or generalization claim. SHAP's author-default imputation during explanation
and zero-mask evaluation are preserved. No post-result candidate tuning.
CoDy/TemGX still require verified model interfaces; TempME/T-GNNExplainer
require compatible trained explainer assets. Missing methods are not defeats.

The host-author QIEA-TGX integration also completed under identical comparison
inputs: mean 2.8164800644, versus Ours 8.8958124161. Ours exceeds it on 10/10
targets. Its native 19 ratios and 500-trial search were retained; it is not
claimed to be the untouched standalone QIEA-TGX implementation. Joint fresh
replay of all three methods passes. This compares the completed methods only,
not the four missing requested baselines. See runs/native_pilot10_comparison.

## Probability presentation correction

Probability rescoring is post-hoc, requested after the absolute-logit comparison.
It uses 100*mean(max(0,p_full-p_removed)), matching the TemGX README formula,
with positive-class link probability and existing host zero-deletion masks.
These are percentage-point drops, not relative percentage reductions. It is
not a reproduction of the paper table: the paper/README/code have documented
metric and retain/remove discrepancies. Frozen Ours was optimized for absolute
logit change, so rescoring does not claim probability-optimized selection.
The 10/10 per-target superiority claim must not be transferred to this metric:
probability scoring yields 7 wins, 1 tie, 2 losses against each completed baseline.
All original artifacts are preserved; input CSV hashes and sigmoid consistency
checks are stored in runs/native_pilot10_probability_rescore/summary.json.

## 2026-10-17 — Superiority claim withdrawn after protocol audit

The user challenged the implausibly low baseline scores. Audit confirms a
material mismatch: our search maximizes deletion change, whereas TGNNSHAP's
paper primary fidelity measures retained-subgraph prediction preservation, and
the host QIEA call explicitly uses factual=True. Earlier replay checks verified
numbers, not task alignment. Fresh native forward evaluation of the same frozen
three methods, ten targets, and two perturbation modes (3120 points) completed.
TGNNSHAP beats Ours on retention fidelity at the fixed budget AND retention AUC
under both zero and mean masking. Zero-mask retained probability errors:
Ours10.0397pp vs TGNNSHAP3.0711pp; mean-mask errors7.1441pp vs1.8421pp.
Therefore withdraw the original/SOTA superiority claim, including its probability
rescore interpretation. Do not describe QIEA factual deletion scores as original
counterfactual performance. All historical data remain; original report texts
are preserved as REPORT.before_protocol_audit.md before withdrawal banners.
Canonical evidence: runs/native_pilot10_protocol_audit/REPORT.md and
COMPARISON_CLAIM_STATUS.json. No baseline tuning or new explanation search done.

## 2026-10-18 — Precise classification of TGNNSHAP

TGNNSHAP is a Shapley/Owen attribution method, not an explicit factual-vs-
counterfactual search with the QIEA mode switch. The completed run used
`shapley_event` / `ShapleyExplainerEvents`, ranked by absolute Shapley values;
no Feature Explainer was run. Its paper primarily evaluates preservation on
retained sparse graphs. Our initial report instead selected deletion-change
metrics from the host evaluator. Describe this as event attribution evaluated
with deletion metrics, not TGNNSHAP running a counterfactual search.
Different objectives alone do not make a common deletion benchmark invalid:
attribution methods can legitimately be evaluated with deletion metrics under
a clearly specified common protocol. The withdrawn claim remains withdrawn
because original-baseline reproduction and protocol alignment were not
established, and the claim was overbroad. Retention results are evidence for
retention only, not proof that Ours cannot win a correctly specified deletion
benchmark. Event vs Feature is explanation granularity, independent of factual
vs counterfactual; Feature uses grouped Owen attribution over event attributes,
timing and source-node information, and needs a separately defined budget.
Source: https://arxiv.org/html/2604.24078 sections 4, 5, 6.1.


## 2026-10-18 — User-directed QIEA native migration, deletion only

Copied 1,751 source/data/checkpoint/target files with identical SHA256 and
dereferenced links; separate five-file missing TGN dependency manifest. No old
project runtime imports, no training, no addition. Native CF-existing Wikipedia
TGAT first ten rows, sparse_ratio0.1; QIEA500 iterations, code-default func_index1.
Source search functions unchanged. Ours port aligns first-layer contexts and
optimizes signed deletion effect; all ten empty/singleton identities pass.
CoDy official search uses an explicit QIEA candidate/model + capped-temporal
adapter, not its paper's native protocol. Inactive-cap trajectory equals official
temporal search on the first fixed target. TGNNSHAP original imputation connector
is pending; do not substitute generic KernelSHAP or old-host scores.

Native probability fidelity in percentage points: QIEA39.13583225,
GreeDy39.32965523, Ours35.48058313, CoDy adapter29.13843067,
native best-of-500 Random23.51197768. Ours does not beat QIEA/GreeDy.
All fifty explanations freshly replayed with a newly loaded native model;
all caps coincide for this cohort, actual sizes differ. No target dropping or
result-driven tuning. Preserve initial import failures and Random JSON-only
retry. See qiea_native/README.md and runs/qiea_native_deletion_pilot10_v2/REPORT.md.


## 2026-10-18 — First route: mechanism-guided combination search v1

User explicitly chose route1 only. Isolated exp/qiea-mechanism-combination-v1,
unchanged native scorer and assets; beam4, single/pair additions, one swap pass,
50,000 unique surrogate sets per query. Old greedy path retained. No native
joint model queries in selection; no route2 correction or QIEA proposal changes.
Four meaningful synthetic search tests pass. Sources/plans frozen before runs.
Development10 and disjoint validation10, native CF-existing Wikipedia/TGAT;
not certified temporal test. QIEA hop cache uses original CSV row indices.

Fidelity (pp), development/validation: old mechanism greedy35.48058/33.63509,
additive+combination24.19175/27.79906, mechanism+combination44.19770/35.19962,
QIEA39.13583/33.78820, native GreeDy39.32966/35.06310. Validation primary paired
differences: search+1.56453pp,95%bootstrap[0,3.93272],2/8/0 wins/ties/losses;
mechanism vs additive with identical search+7.40056pp,[1.65172,14.43215],6/4/0.
Versus QIEA+1.41142pp but[-1.64572,5.70015]; no stable superiority claim.
The gate requiring both primary lower bounds>0 fails. GreeDy has one extra
deleted-event allowance on validation rows3 and7 (native rounding); its mean
is not a strict common-budget headline. Two validation cases hit the frozen
score ceiling. One development case loses true fidelity despite improving
surrogate score; keep this surrogate-exploitation evidence.

Jobs26561/26562/26563 complete. One hundred independent native explanation
replays and all locked provenance hashes pass. No extra training or sweeps.
See combination_v1/PROTOCOL.md and runs/qiea_combination_v1/REPORT.md,analysis.json.


## 2026-10-18 cross-model native CF campaign: target NOT met

Wikipedia/Reddit x TGAT/TGN, native pretrained assets, deletion-only CF-existing; 10 development and 10 fixed disjoint confirmation queries per cell. Native QIEA/GreeDy/Random and official CoDy with disclosed QIEA/cap adapter. Two frozen candidates: native-corrected mechanism proposals and cardinality-budgeted search. No target replacement, no training, no native-source edits.

Latest v2 confirmation fidelity pp: 22.56761 / 74.10125 / 36.35778 / 45.18151; QIEA 30.8664 / 72.8515 / 42.5045 / 69.6199. Only Reddit TGAT beats all four in mean. No stable SOTA superiority or universal mechanism transfer claim. Both candidate versions share confirmation queries; selecting a version by those results cannot be called untouched confirmation. GreeDy retains original rounding budget; TGN retains frozen memory and native batch-coupled masking; partial surrogate computation adds cost beyond the <=500 native full-query cap.

40 identity checks and 14 joint recompositions pass; v1 audits replay600 (including repeated baselines), v2 replays80, max probability error0. Portability and audit-import failures retained. Posthoc diagnostic cases distinguish missed search proposals (TGAT examples) from incorrect surrogate ranking (TGN examples); these did not change selection. Reports: runs/qiea_cross_model_v1/REPORT.md and runs/qiea_cross_model_v2/REPORT.md.
