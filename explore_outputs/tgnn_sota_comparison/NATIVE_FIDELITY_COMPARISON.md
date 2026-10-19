# Native fidelity comparison: scope and source audit

2026-10-17. Researcher requested one existing native evaluation pipeline and a
paper-style table containing only Dataset, Model and Fidelity for TemGX,
TempME, T-GNNExplainer, CoDy, TGNNSHAP and the current interaction-aware candidate.
AUFSC and Time are excluded from the presentation table. This file contains a
comparison specification and source audit, **not completed benchmark results**.

## Current decision — supersedes the initial choice below

The researcher subsequently requested a contemporary explainer author's framework
instead of T-GNNExplainer as the main host. The implemented host is now the
official TGNNSHAP repository at `0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d`.
See [native_framework/README.md](native_framework/README.md) for runnable commands,
source distinctions, the native fidelity definition, smoke evidence, and pending
integration. The T-GNNExplainer metric below is retained as historical audit,
not the selected metric. No results were used to choose the host or metric.

Execution update: Ours is now ported and ran on ten real temporal-test targets
using a provisional first-epoch checkpoint. See
[first execution report](runs/ours_native_heldout_epoch1/REPORT.md).
Full native training and a dependent final-checkpoint replay are still pending.
The initial implementation-pending notes below are historical. Target overlap
was audited and a separate prospective temporal-test correction is documented
in PREREG_OURS_NATIVE_HELDOUT.md. No six-method comparison is complete.

## Initial evaluation lineage (superseded)

Use the T-GNNExplainer evaluation lineage. The available local implementation is
the explicitly identified reproducibility repository
https://github.com/m-krastev/fact8-temporal-graph at commit
`f07f2ad222faf6df748318f47045bed637a05402`, located at
`/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/T-GNNExplainer`.
Do not describe this fork as the authors' unchanged original release.

Its `tgnnexplainer/xgraph/evaluation/metrics_tg_utils.py:fidelity_inv_tg`
returns `z_selected-z_original` when `z_original >= 0`, and the reverse when
`z_original < 0`. These inputs are logits, confirmed by
`method/tg_score.py:_get_model_prob(logit=True)`. The search reward and evaluator
treat larger values as better, despite a contradictory old function docstring.
The native masking/evaluator retains `base_events + selected_candidate_events`;
base events outside the candidate cap remain visible. Preserve and disclose that
context rather than silently calling it full-history deletion or a full-subgraph
retention test. Select one common point of the native sparsity grid before runs.
Do not mix this quantity with clamped probability drop or absolute retention error.

## Why not freeze the TemGX screenshot numbers as our benchmark

The screenshot is Table 1 of the ICLR 2026 paper:
https://proceedings.iclr.cc/paper_files/paper/2026/file/36bc2989d4b3371654fce3cb9a1a6889-Paper-Conference.pdf
Appendix E reports five seeds, L=2 and k=50. Its link-prediction metric describes
logits on an explanatory subgraph. The public repository README instead specifies
`max(0,p_full-p_cf)` after removal. In the inspected public
`link/scripts/temgx.py`, lines414–427 pass the complement of `allowed_ids` to
`edges_to_drop`, thereby **retaining** the selected events; lines725–726 then
compute clipped probability differences. The unused helper
`temgxlib/explain/metrics.py` defines still different quantities.
These are material protocol differences. No paper number may be copied next to
our result and labeled a matched rerun. The initial proposal selected the clearer
T-GNNExplainer lineage. Subsequent researcher steering supersedes that host choice;
retain this discrepancy record.

## Table contract

| Dataset | Model | TemGX | TempME | T-GNNExplainer | CoDy | TGNNSHAP | Ours |
|---|---|---|---|---|---|---|---|
| UCIM | TGN | — | — | — | — | — | — |
| UCIM | TGAT | — | — | — | — | — | — |
| Wikipedia | TGN | — | — | — | — | — | — |
| Wikipedia | TGAT | — | — | — | — | — | — |

This is the requested screenshot layout, with an added TGNNSHAP and Ours column.
Every dash means **no comparable measured result yet**, not zero.
Dataset/model scope is being clarified: exact screenshot scope requires UCIM and
a TGN extension of our TGAT-specific candidate; existing assets support starting
with Wikipedia/Reddit on TGAT. Do not silently replace either scope.

Final cells must contain mean ± sample standard deviation across five seed-level
means over the same locked targets, at the same declared explanation budget.
All methods in a row share one checkpoint, temporal history and native evaluator.
Report exact code/checkpoint versions and any necessary method adaptation in a
table note. A factual score applied to a counterfactual method is cross-objective
evaluation; it must not be described as that method's native objective.
Keep failures in a separate raw ledger; do not silently drop method-specific
queries or fabricate complete cells from a successful subset.

## Integration state

- The current Ours is a six-candidate pair-deletion method. Larger retained
  coalitions and TGN memory are not yet implemented or verified; old pair gains
  cannot populate this table.
- Existing local simplified benchmark adapters are not approved as official
  baselines. In particular the TemGX adapter uses hard-coded similarity and
  resistance values and is unsuitable as a faithful native baseline.
- Official TempME and TGNNSHAP sources were obtained under `sources/`.
  TempME requires a compatible trained explainer and motif preprocessing.
  TGNNSHAP event-level KernelSHAP and its native absolute-value ranking must be
  preserved; do not replace it with single-event deletion scores.
- T-GNNExplainer navigator weights must match the selected backbone and feature
  construction. CoDy and TemGX search/selection logic need verified calls into
  the chosen native evaluator. No six-method comparison has run yet.
