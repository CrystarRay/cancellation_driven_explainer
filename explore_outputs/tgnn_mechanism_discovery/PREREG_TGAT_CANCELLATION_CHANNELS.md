# TGAT cancellation: attention weights versus representation content

2026-10-15. Frozen before channel outcomes. Candidate-only mechanism experiment.

## Question and anchor

Does cancellation between two groups of physical lower-history packets persist
when top-layer attention weights cannot respond to deleting B? Conversely, can
attention-weight changes alone reproduce cancellation? Anchor: original two-layer
TGAT, K=10, frozen Wikipedia/Reddit checkpoints, exact-cancellation records.
No training, vendor edits, TGN experiment, novelty or temporal-specificity claim.

## Cases and budget

Development: reuse ALL 100 queries/dataset from cancellation_condition_features;
these have known full-model cancellation labels but unexamined channel outcomes.
Replication: next 100 structure-only SHA256-priority probes/dataset using the same
seed/test frame, excluding every earlier selected context/target and inherited
exclusions. Preserve same panel/focal-selection rule; no outcome-based replacement.
Both sets/datasets and source/assets are globally locked BEFORE any channel outcome.
Two preparation jobs plus four outcome jobs, one CPU thread each, 60 minutes/job,
no GPUs or adaptive sweeps.

## Intervention definition

Use old and forced-new root membership at the SAME outside timestamp. Preserve
strict temporal visibility, no-backfill deletion, retained-event panel, and the
same physical focal packet chosen by local deletion-delta norm, NOT top outcomes.
The lower layer is always recomputed normally under deletion: this study isolates
how lower-history changes are consumed by the TOP aggregator, not every softmax
in the recursive model.

The direct-only reference deletes B at the top layer but freezes lower histories.
For each physical subset (none, focal p, complement c, all), compute its updated
query/keys, values and root representation. Three independently clamped channels:
- W (bit1): updated top attention distribution from query/keys, or direct-only W.
- V (bit2): updated projected Value input, or direct-only Value input.
- R (bit4): updated root state into attention residual AND merger, or direct-only R.
Root-to-query changes belong to W, not R. Keys affect W only. Edge/time/mask are
identical across subset/channel comparisons. Attention is frozen to the
DIRECT-ONLY masked reference, not unmasked weights that would include deleted B.
This controls direct support removal/renormalization identically in every arm;
when B is not a top event the reference is exactly the unmasked distribution.
Native all-masked softmax behavior is retained, never silently zeroed/redefined.

Save all 8 W/V/R cells. Main contrasts:
111 normal; 011 in W,V,R order (bits6) fixed attention/content+root;
100 (bits1) attention only/content+root fixed; 010 (bits2) Value only;
001 (bits4) root bypass only. All-zero must equal direct-only.
These are internal activation interventions; not necessarily naturally reachable
histories. No unique causal percentage is inferred.

## Outcomes and gates

Use d=unmasked logit minus intervened deleted logit. Common d0 is direct-only.
For EVERY cell save dp,dc,da; ep=dp-d0,ec=dc-d0,ea=da-d0 and exact J=ea-ep-ec.
Reuse qualification: >=2 physical packets and stable focal; ep*ec<0;
min(|ep|,|ec|)>=.01; max(|ep|,|ec|)-|ea|>=.01;
max(|dp|,|dc|)-|da|>=.01. Report all eligible readouts, not only full positives.
Primary context is old; new context and modulation are separately reported.

For each arm report qualified counts/query coverage and within-query averaged
eligible-readout rates, plus retention among full-model positives. Retention uses
full-positive readouts as denominator within each query, then averages queries
with >=1 full positive. Also report meaningful opposition irrespective of gain.
10,000 query bootstrap, seed20261015, paired contrasts,95% percentile intervals.
Do not treat readouts as independent samples or compare overlapping CIs as a test.

Evidence gates (must replicate on BOTH datasets and development/new sets):
- Fixed-attention existence: >=10 queries contain a qualified bits6 cancellation.
  Passing falsifies an explanation requiring TOP attention reweighting for every
  cancellation; it says nothing equivalent about lower-layer softmax.
- Substantial fixed-attention retention: >=30 queries with full cancellation and
  query-weighted retention>=.50 with 95%lower>.30.
- Attention-only existence: >=10 qualified queries in bits1.
- Value-only existence: >=10 qualified queries in bits2.
- Root-only existence: >=10 qualified queries in bits4.
No universal necessity/sufficiency, temporal specificity, or dominant-channel claim.
Compare bits6 vs bits1 retention by paired query bootstrap descriptively; call it
higher only if paired lower CI>0 in both datasets/sets. Do not tune thresholds.

Save exact factorial (Mobius) singleton/pair/triple interactions of ea across WVR.
Report signed and absolute distributions in logit units, no additive influence shares.
Save root/neighbor path counts to distinguish Value-only cancellation from root reuse.

## Integrity checks

Unmasked identity in all cells <=1e-6. All-zero equals direct-only, all-on equals
exact/native full deletion <=1e-5. Development full records must match archived
exact readouts and prior native profiles <=1e-5. Replication full validated against
native no-backfill deletion for every readout in both contexts. First three panel
readouts/query/context: independently execute native module hooks for p/c/all in
ALL8cells; ensure cleanup and agreement <=1e-5. Smoke first two cases repeats in
full; all errors raw. Audit algebra, memberships, selected focal, source/assets,
new selection/exclusions, full replay, gates, paired uncertainty and smoke identity.
Document failed checks; no changing hypotheses after labels.
