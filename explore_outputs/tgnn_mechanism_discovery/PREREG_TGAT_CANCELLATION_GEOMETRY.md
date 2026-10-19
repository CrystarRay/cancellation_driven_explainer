# History-change directions versus path-readout directions

2026-10-15. Frozen before direction-intervention outcomes. Candidate-only follow-up.
Original two-layer TGAT/K10 Wikipedia/Reddit checkpoints;no training/vendor edits,
TGN experiment,new cohort,novelty or temporal-specificity claim.

## Anchor and common space

Reuse all400 cases from the previous channel/nonlinearity studies,100 development
and100 existing-replication queries/dataset. Prior labels are known. Keep identical
panels,p/complement,no-backfill,direct deletion,outside timestamp,old/new forced
root membership. Fixed TOP attention and fixed TOP LayerNorm statistics/root-merger
and decoder ReLU masks, anchored at direct-only deletion, exactly as previous study.
Lower historical computation remains native. This tests that conditional affine
mechanism, not the original globally nonlinear model or why training learned it.

All physical packets are outputs of the SAME first-layer TGAT encoder in the SAME
hidden feature coordinates. Work BEFORE root/neighbor role-specific projections,
not in concatenated pre-LN/root spaces with mismatched roles/dimensions.
For each effective physical packet j,delta_j=h_factual-h_B_deleted in R^d.
Its exact scalar coefficient a_j is the affine score derivative w.r.t. that hidden
packet. Root: pre-LN coefficient first d coordinates + direct merger-root coefficient.
Neighbor: fixed per-head attention × output-projection transpose × Value hidden
projection. Keys have zero derivative under fixed attention. Both endpoints included.
Then e_j=a_j dot delta_j; ep=e_p;ec=sum(other packets);ea=ep+ec.
The direct-only d0 remains common,factual score remains native.

## Four cells, unchanged individual L2 norms

One common nonzero donor d gives u_delta and u_a. Cells:
- actual: original a_j and delta_j.
- same_history_direction: original a_j;delta'_j=||delta_j||u_delta.
- same_readout_direction: a'_j=||a_j||u_a;original delta_j.
- both_same: both direction replacements.
Zero-norm individual vectors remain exactly zero. No magnitude tuning.
Primary donor is the already locked focal p: its own effect is unchanged in ALL4
cells. Its choice used local change norms before original top route outcomes.
If donor history/readout norm<=1e-12, mark direction intervention undefined, keep
case/readout and report denominator; never replace donor based on results.

One PREDECLARED sensitivity donor: largest old-context local-change norm among
non-focal physical packets also present in the new context;ties group,row. Lock
its semantic packet name from OLD input metadata, then use that packet in both
contexts. No alternative if absent or zero; report coverage and conditional results.
Primary conclusions remain primary; sensitivity cannot rescue a failed gate.

## Native realization and raw evidence

Keep native learned parameters unchanged. Same-history cell injects new local
history deletion deltas. A same-readout effective coefficient has an equivalent
norm-preserving input realization: Householder Q_j maps a_j/||a_j|| to u_a, so
Q_j^T a_j=||a_j||u_a. Native delta Q_j delta yields exactly the intervened linear
readout score. If directions coincide use identity;zero a_j uses identity.
This is an internal affine-path readout intervention validated through equivalent
activation rotations, not a globally retrained/tied decoder or natural graph edit.
The readout cell keeps history changes in the mathematical factorization; its
native validation realizes it through an equivalent activation rotation.

Save every packet coefficient/delta vector in compressed NPZ indexed from raw JSON;
all cells/donors effects,norm errors,physical J and undefined cases remain auditable.
Float64 vector construction/dots;native module outputs remain float32. No whitening
or hidden-basis changes;norm/direction claims use this shared Euclidean coordinate
system and are invariant to a COMMON orthogonal change of that space.

## Outcomes, no threshold/selection rescue

Same qualification as earlier:>=2 physical packets and stable p;ep/ec opposite and
>=.01 magnitude each;max(|ep|,|ec|)-|ea|>=.01 AND
max(|dp|,|dc|)-|da|>=.01. These are independent maxima;the maximizing blocked group
need NOT be identical. d_p=d0+ep,etc. No stronger same-group claim.

Primary context=old;new context separately reported. Primary denominator uses
physical eligible readouts with defined focal donor;all original-positive losses
and all undefined physical readouts are separately disclosed. Within each query
compute proportions,then average queries.10000 query bootstrap seed20261015.
Report qualification/rate/query coverage;qualified and oriented retention among
ACTUAL AFFINE positives;sign-opposition retention (ep*ec<0 WITHOUT .01 threshold);
meaningful-opposition retention;created positives;projection budget and normalized
cancellation C=(|ep|+|ec|-|ea|)/(|ep|+|ec|),zero for zero budget. Save paired changes.
A qualification loss alone cannot establish loss of opposing directions.

Gates require BOTH datasets and BOTH existing cohorts,primary donor,old context:
- Differing readouts alone can sustain qualified cancellation if same_history has
  >=10 qualifying queries/set. Strong persistence:>=30 actual-positive queries,
  oriented qualification retention>=.50 and95%lower>.30.
- Differing history changes alone: analogous same_readout gates.
- Dependence on history-direction heterogeneity under THIS donor intervention:
  same_history sign-opposition retention<=.50 and95%upper<.70 in ALL4sets.
- Dependence on readout-direction heterogeneity: analogous same_readout gate.
Do not call these unique or universal natural necessity/sufficiency.
Both_same cannot show opposition algebraically: all e_j share the sign of
u_a dot u_delta with nonnegative norm multipliers. Its zero is a SANITY CHECK,
never evidence of novel mechanism or two-factor causal interaction.
Alternate-donor sensitivity is descriptive,no new success threshold or rescue.

## Checks and budget

4 single-CPU-thread jobs,60minutes/job,no GPUs. All sources/tests/old inputs/assets
and protocol locked before new outcomes;separate source archives. Smoke2 then full.
All actual-cell p/c/all/d0 match previous fixed-attention+LMD outcomes<=1e-5.
Own-anchor unmasked identity<=1e-6,all zero-change reference<=1e-5.
Every packet norm preservation relative error<=1e-10 in float64;zero vectors exact.
Primary focal term unchanged<=1e-10;Householder dot equivalence<=1e-10 times
max(1,projection budget). Sum reconstruction/physical J<=1e-10 times score budget.
First3 panel events/query/context:both donor schemes,all4cells,p/c/all independently
run native module hooks<=1e-5. Native realizations preserve injected delta norms
within relative1e-5. All unchanged learned model parameters,hook cleanup verified.
Raw vectors/NPZ hashes,cohorts/focal/sensitivity-donor choice,all4algebra/labels,
bootstrap/gates,smoke prefix,source/archive/old evidence independently audited.
