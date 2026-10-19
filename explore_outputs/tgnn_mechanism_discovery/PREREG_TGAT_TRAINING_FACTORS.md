# Training factors: controlled follow-up on saved TGAT states

Candidate-only follow-up, authorized by the researcher to carefully verify the
direction/magnitude/history explanation. The previous training endpoints and
their cosine/norm summaries have already been inspected. This protocol freezes
NEW interventions before their outputs; this is not an independent confirmation
on unseen cases. Original frequency gates and failed When predictions stand.

## Fixed inputs and budget

Use the existing origin lock, the same32 probes/B/focal packets per dataset,
Wikipedia/Reddit, seeds101/202/303. States: normal step0 (I), normal step1024 (N),
shuffled step1024 (S). No training, new seeds, case selection, tuning, early
stopping or checkpoint selection. CPU FP32 inference, float64 vector arithmetic,
one compute thread/job, at most two concurrent dataset jobs,20min/dataset job.
Audit has a separate20min CPU budget. A fixed first2-case smoke (all states and
seeds, Wikipedia only,5min CPU) precedes the full jobs; no outcome-based tuning
or exclusions are allowed. No GPU request. Source/asset/checkpoint
hashes are locked before factor and hybrid outputs, after synthetic checks.

## A. Conditional readout factors (not a full nonlinear causal decomposition)

For every physical packet j, stored effective readout w_j and local deletion
change d_j obey t_j=w_j dot d_j in the common172-dimensional first-layer hidden
coordinate. Effective w is conditional on direct B masking, attention and
LayerNorm/ReLU clamps; it is NOT an independent network parameter.

Contrasts I->N and S->N, separately, no pooling. Factorize w=n*u, n=||w||.
For every query evaluate all eight cells that independently take u, n, d from
the reference or N state. Paths/focal identity must match exactly. No alignment
is fitted: within-seed coordinates are inherited from the same initialization;
this convention and possible representation drift limit the hybrids' meaning.
If any n<=1e-12 in either endpoint, direction decomposition is undefined for that
query: retain and report it, do not substitute a direction. Coverage>=24/32 per
seed is needed for a stable-factor claim.

Primary scale-invariant measure C=(|ep|+|ec|-|ep+ec|)/(|ep|+|ec|), zero for a
budget<=1e-12; ep is the fixed focal term, ec all other packet terms. Also report
opposition and strong recursive cancellation: opposite signs, both magnitudes
>=.01, max(|ep|,|ec|)-|ep+ec|>=.01. This auxiliary label excludes the direct B
effect and is NOT the previous full nonlinear qualified label.

Use all-order Shapley attribution across the three factors (u,n,d); record all
cells, final-minus-revert-one contrasts, each seed and signed contributions.
Contributions sum to the total endpoint change, can be negative, and are NOT
unique causal shares of task training. Report no percentages of a near-zero
total. Global uniform multiplication of all n cannot change C; nonuniform packet
norm allocation can. Include a control normalizing each state's complete w
matrix to unit Frobenius norm; same C must result (1e-10 tolerance).

Each factor/metric/contrast has its own internal stability criterion: coverage
>=24 every seed, signed Shapley contribution>0 in all3 seeds, mean>=.05 on BOTH
datasets. Direction's designated metric is C, magnitude's is strong-recursive
rate, representation's is C. I->N and S->N must BOTH pass before an overall
stable-factor statement. These criteria cannot rescue prior failed gates.

## B. Full nonlinear interface/module hybrids

Evaluate all3x3 combinations of donor first-layer/interface activations and
receiver upper-layer+decoder computation (I,N,S), all32 probes/seeds/datasets.
The donor supplies the entire upper input interface: first-layer root/neighbour
hidden vectors, top time/edge features and masks, including donor padding and
donor local B-deletion changes. The receiver supplies top attention, LayerNorm,
merger and decoder weights. This is an activation hybrid, not an input-reachable
history or a parameter intervention isolating only readout direction.

For each cell use the donor's unmasked, direct-only B mask, p, complement and all
deletions; run dynamic attention and all original nonlinearities. Compute the
original exact qualified label with the same .01 thresholds and both recursive
and complete blocking gains. Also report C_native=(|ep|+|ec|-|ea|)/budget,
budget=|ep|+|ec|; retain negative values and interactions (do not force additivity).
Zero-budget convention is0. This metric is invariant to positive global logit
scaling but is not a pure angular measure in nonlinear models.

Independently replay ALL five logits of EVERY cell through the native model
with upper-interface hooks (same modules, independent execution path). Explicit
route/native errors<=1e-5; unmasked diagonal<=1e-6. All diagonal effects and
qualified labels reproduce the frozen origin diagnostics (effects1e-5, identical
labels); original effective vector/delta diagonals checked to1e-5 absolute.
No tolerances silently widened. Failures stop inference and get disclosed.

For I->N and S->N compute two-factor Shapley contributions (interface,upper)
to both exact-qualified rate and C_native. Stable-module criteria: every seed's
contribution>0, mean>=.05 BOTH datasets, separately per metric/contrast.
Interaction is reported; no unique mediation or direction-causal conclusion
follows even from a passing upper-module gate. Off-diagonal distribution shift
is a material limitation. A hybrid may be poorly calibrated or nonfunctional.

## Verification and reporting

Synthetic algebra, Shapley-efficiency, zero-norm and scale controls before lock.
Independent audit recomputes all factors/labels/attributions from raw vectors
and cell logits, checks every stored native replay, fixed coverage and hashes,
and freshly replays the first2 cases in every3x3 cell for both datasets/all seeds.
Keep failures, raw outputs, commands, Slurm accounting and complete source
snapshot. Update report/changelog/comparability/handoff only after inspection.
No literature novelty, universal TGNN claim, convergence, or explanation of why
the objective prefers a geometry is established by this bounded experiment.
