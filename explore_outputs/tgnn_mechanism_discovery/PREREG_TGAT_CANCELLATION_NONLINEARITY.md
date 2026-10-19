# Which downstream computations are required for historical-path cancellation?

2026-10-15. Candidate-only follow-up, frozen before NEW intervention outcomes.
Original two-layer TGAT/K10 checkpoints, Wikipedia/Reddit; no training, vendor
changes, TGN runs, novelty or temporal-specificity claim.

## Cases and fixed scope

Use ALL cases from the previous channel experiment: 100 development and100
replication queries/dataset (400 total), unchanged retained panels, norm-selected
focal p, complement c, direct deletion, no-backfill and fixed-clock old/new contexts.
Both sets have previously examined full/channel labels. The replication split is
an existing named split, NOT a newly selected independent cohort for this follow-up.
All nonlinearity outcomes are new and globally locked before computation; no
outcome-dependent exclusions/replacement or new feature/condition search.
Budget:4 single-CPU-thread jobs,60minutes/job,no GPUs, two-case smoke then full.

## Factorial intervention

Within EACH normal and fixed-TOP-attention condition (prior channel bits7/6),
freeze any subset of three downstream operations, all8 combinations:
L(bit1): TOP attention LayerNorm mean AND variance, on BOTH query endpoints.
M(bit2): BOTH top root-merger ReLU activation masks.
D(bit4): final affinity/readout ReLU activation mask.
Bits0=native downstream;1=L;2=M;4=D;3=LM;5=LD;6=MD;7=LMD.
Lower attention, representations and lower nonlinearities remain native.

Anchor is the common DIRECT-ONLY masked reference: top deletes B, lower histories
frozen. Its top attention, pre-LN state, LN output, merger preactivations, decoder
preactivation and logit determine the frozen statistics/gates. Same reference for
p,c,all,all8cells,and normal/fixed-attention conditions. No post-route choice.
Fixed LN uses y0+(z-z0)*gamma/sqrt(var(z0)+eps), algebraically fixed-mean/variance
normalization, with the native anchor output y0 preserving its float32 value.
Fixed ReLU uses (preactivation>0 at reference)*current preactivation, NOT a constant
output, so active units keep slope1 and may transmit negative values after changes.
At zero preactivation use closed gate. All learned weights/biases remain frozen.

These are deletion-conditional internal hybrids. The factual unmasked logit is
kept native; direct-only d0 is identical in all interventions. Do NOT describe this
as one globally linear trained model or a naturally reachable modified history.
An independent own-anchor unmasked check verifies identity for all8cells.
The anchor depends on B and its direct mask, so this is not a before-deletion
history-only predictor or a unique attribution of naturally occurring causes.

## Raw effects and decision rules

For every retained event/context/attention condition/cell save d0,dp,dc,da,
ep=dp-d0,ec=dc-d0,ea=da-d0,exact physical J=ea-ep-ec and all failed labels.
Same qualified cancellation criterion: >=2 physical paths and stable p; ep/ec
opposite and >=.01 magnitude each; recursive AND complete-effect blocking gains
>=.01. Use all eligible readouts, not an outcome-selected panel.

Primary context=old. Report each cell's qualified count/query coverage/rate and
retention among THAT attention condition's native-downstream positives; also
oriented retention (qualification AND ep/ec sign orientation maintained).
Within-query proportions then average eligible/positive queries.10000 query
bootstrap seed20261015,paired contrasts,no independent-event inference.

Per-attention-mode replicated gates (BOTH datasets and BOTH existing splits):
- Existence under each clamp: >=10 qualifying queries/set.
- Substantial all-frozen retention: >=30 native-positive queries; oriented
  retention>=.50 and95%lower>.30. Opposite-orientation new cancellations cannot
  count as retained mechanism.
- A dynamic step is substantially required under this conditional experiment
  only if its single-clamp ORIENTED retention<=.50 and95%upper<.70 in ALL4sets.
  Otherwise do not call it generally necessary, even if some cases disappear.
Also report conditional single-clamp losses and all pair/triple combinations,
without assigning unique causal percentages. Preserve every failed gate.

Fixed-attention+LMD is the affine-survival test. Exact affine coefficients at the
reference must reconstruct p,c,all indirect effects (g dot reference-minus-changed
boundary coordinates) <=1e-5 and physical J<=1e-5. Coordinates concatenate the
TWO endpoints' pre-LN states and root-merger inputs. Check boundary a=p+c shifts
<=1e-5. Save exact projected effects, coefficient norm and boundary alignment.
These projections EXPLAIN the affine surrogate algebra, not prospective accuracy.
Opposing final effects need not mean hidden vectors have negative cosine.
Dynamic-attention+LMD can retain upstream softmax/content interaction, so J there
need not vanish. Do not call that cell globally affine from raw history inputs.

Descriptive monitors, no predictive claim: per-route top-LN std ratio/mean shift,
merger and decoder ReLU gate-flip counts/fractions vs reference, and clamp-induced
signed/gain changes. No selection based on these monitors or adaptive new cases.

## Integrity

Global lock includes source/tests/vendor/config/assets/old plans/outcomes/protocol.
Native-downstream cells reproduce prior channel bits7/6 for EVERY event/route;
normal full deletion also matches native no-backfill inference for EVERY readout.
First3 panel events/query/context,p/c/all,2attention modes,all8clamps independently
validated using native module hooks. Two-case smoke exactly repeats in full.
Unmasked own-anchor identity<=1e-6;zero-change/direct reference<=1e-5; prior/native/
affine/additivity checks<=1e-5. No tolerance relaxation or source mutation afterlock.
Independent postprocess audits raw effects/labels/orientation/bootstrap/gates,
source/assets/archive/old evidence,case alignment,full/smoke replay and affine proofs.
