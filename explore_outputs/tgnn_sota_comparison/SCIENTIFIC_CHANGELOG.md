# Scientific change log

2026-10-17: Researcher requested an established contemporary explainer host and
native methods. Superseded the proposed T-GNNExplainer evaluation host with the
official TGNNSHAP repository. Added orchestration around unchanged author
selection/evaluation code, an explicit SHAP API compatibility bridge, official
CoDy/TemGX/TempME launchers, a candidate plugin interface, and strict five-seed
fidelity table output. The host metric is absolute deletion logit change; old
signed-pair probability gains are not transferred. Only synthetic infrastructure,
import and CLI checks were performed. No candidate port, learned-model benchmark,
SOTA superiority claim, or alteration of frozen prior evidence.

2026-10-17 (next authorized step): Ported Ours to native two-layer DyGLib-TGAT.
All computational events are candidates; summed singleton first-layer responses
feed unchanged native top attention/projector/head. Extended pair selection to
deterministic greedy coalitions at all cardinalities, with absolute deletion
logit objective matching the existing host metric. Synthetic identity/mask
audit passed, followed by ten real temporal-test targets on a frozen first-epoch
native checkpoint. Candidate source and both target protocols were frozen
before corresponding outcomes. Native target audit found 7/10 original targets
in actual training due to inconsistent loader split ratios; preserved that
diagnostic and prospectively created a separate true temporal-test pilot.
Full native training remains active; a dependent same-target final-checkpoint
run is queued. No baseline superiority claim or alteration of old pilot evidence.

## 2026-10-17 — Completed checkpoint and bounded ten-target comparison

Native training (26532), frozen Ours replay (26535), and independent audit
(26536) completed successfully. Completed-checkpoint Ours mean native Fidelity+
is 8.8958124161 on the same ten held-out targets. User narrowed the next step
to a quick ten-target comparison; no full benchmark or additional training.
Native TGNNSHAP (26541) completed ten targets; mean 3.2049521923. Ours is
higher on each of the ten targets. Fresh replay of both runs (1040 evaluation
points total) passed. This establishes only this small-sample native-host
comparison, not general superiority. Host-author QIEA-TGX run 26542 remains
in progress; four other requested methods are not yet comparable here.
Protocol and job records: PILOT10_COMPARISON.md and runs/native_pilot10_baseline_jobs.json.

QIEA-TGX host integration (26542) subsequently completed all ten targets:
mean Fidelity+ 2.8164800644; Ours is higher on all ten targets. Joint audit
26543 completed: 1560 native evaluation points replayed across three methods,
maximum discrepancy 8.41065e-7. Final bounded report:
`runs/native_pilot10_comparison/REPORT.md`. All pilot jobs are complete; no
additional training or full benchmark has been launched. Four originally
requested baselines remain untested.

## Probability-metric correction after user review

The user's requested probability-scale fidelity was not aligned with the prior
absolute-logit primary metric. The old 8.895812 result is not a percentage.
Rescored the identical frozen explanations/targets/budget using the TemGX README
formula mean(max(0,p_full-p_removed)): Ours 52.1425%, native TGNNSHAP 6.9966%,
host QIEA-TGX 4.1687%. Also retained unclipped signed differences (42.9515%,
6.8335%, 3.9832%) and absolute differences in the audit, without selecting a
formula for its ranking. Under clipped probability drop, Ours wins/ties/loses
7/1/2 against each baseline. The earlier 10/10 claim applies ONLY to the prior
absolute-logit metric, not probability fidelity. Ours increases link probability
on 3 targets; these receive zero clipped-drop score. No re-selection or tuning.
Report: runs/native_pilot10_probability_rescore/REPORT.md.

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
