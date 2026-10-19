# Cross-model native counterfactual campaign, 2026-10-18

Current research: runs/qiea_combination_v1, fixed TGAT mechanism+combination.
Branch exp/qiea-cross-model-cf-v1; candidate-only work. No training.

Scope: Wikipedia/Reddit x native TGAT/TGN. Four existing competitors are native
QIEA, native GreeDy, official CoDy search with the existing QIEA candidate/cap
connector, and native Random best-of-500. Random is a control, not a SOTA method.
All use the copied released checkpoints and native CF-existing target CSVs.
Deletion only, probability drop 100*(p_full-p_deleted), in percentage points;
no absolute value, clipping, or relative percentage. QIEA cap max(1,floor(.1*N));
GreeDy retains original round(.1*N), and mismatches are explicitly flagged.
Native TGN uses checkpoint memory with updates forbidden, as original QIEA;
this does not establish trajectory-replay counterfactual explanations.

Development: original CSV rows 0..9 for each cell (Wikipedia TGAT already seen).
Confirmation: original CSV rows 20..29 for every cell, fixed now before search;
no filtering or replacing unfavorable cases. This is disjoint from this campaign's
10 development cases and the previous Wikipedia TGAT validation rows 10..19;
not certified unseen across all previous research or a temporal test split.

Stage 1: unchanged TGAT scorer+combination, beam4, 50k surrogate-set ceiling,
one swap pass. TGN port superposes lower-layer native batch-slot responses,
retaining the original head-mask batch behavior and dummy negative root.
Empty/singleton logit identity required within 1e-5 before accepting a port.
This TGN port is an architecture-specific adaptation, not identical TGAT math.

If stage 1 fails to exceed every baseline in development, allow ONE additional
candidate: same mechanism proposals, native joint-score correction/refinement.
Before execution freeze its exact query ceiling/search procedure in a versioned
protocol. No baseline outputs may be used as proposals. Keep stage 1 results.
Only one final candidate is taken to the confirmation cohort. Do not tune on
confirmation or draw successive confirmation batches until one wins.
Compute ceiling: two CPU hours for this initial campaign; no full benchmark.

Success target: candidate mean fidelity strictly exceeds each of four methods
in every cell; report separate strict-common-cap vs original-round comparisons.
Preliminary mean wins are not stable SOTA superiority: report paired per-case
wins/ties/losses and 95% query-bootstrap intervals, seed20261018, 10k resamples.
Report failure honestly if success target is not reached within bounded work.

Freeze target rows/plans, sources, configs, checkpoint hashes before selections.
Record selection sets, actual native probabilities, budgets, model query counts,
wall time, and truncated surrogate searches. Freshly load each backbone for
independent replay of all reported explanations; check frozen memory unchanged.
No modification of frozen prior runs or native baseline code.
