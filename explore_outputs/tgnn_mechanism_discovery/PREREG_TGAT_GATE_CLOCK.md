# TGAT aggressive mechanism falsification: gate × clock and bounded oracle

2026-10-15. The researcher explicitly approved the three-stage proposal.
Anchor: exp/sampling-cliff-pilot@54b6353 plus archived path-direction run 26024,
its source/asset hashes and original two TGAT checkpoints. Candidate-only,
no training, vendor changes, TGN work, or global novelty claim.

## Stage A: direct admission versus time-dependent recursive interaction

Reuse the previous path-direction 100 Wikipedia +100 Reddit query contexts as
examined exploratory development. Previous natural outcomes are already known;
the new counterfactual off-diagonal outcomes have not been inspected. Preserve
all cases; do not claim this stage is untouched holdout.

At each of the four original equal-spaced times t0=outside_control,
t1=crossing_outside, t2=crossing_inside, t3=inside_control, force either the
original OUTSIDE root sample membership (gate 0) or original INSIDE root sample
membership (gate 1). Use the same entering X/departing A, same retained events,
both endpoints, and trained model. Force the root (node, query cutoff) sample
consistently at every recursive depth, including the one-layer root state.
All other sampling calls remain native strict-before-cutoff recent-K. Event
timestamps and all encoded lags follow the selected time, independent of gate.
Only visible events may be forced; do not introduce future information.

Deletion is mask-after-fixed-K/no-backfill at every call. Under forced gates,
select the unmasked fixed root IDs first, then mask B and pad using native
ID-0 values. Never refill with another event. Unforced recursive calls retain
native retiming and no-backfill deletion. The old-time gate-1 cell is an explicit
forced neighbor-admission control, not a naturally sampled graph. It is one
matched admission operator, not every possible generic GNN replacement.

Record all eight baseline states before selecting readouts. The targeted panel
is retained root events plus A/X lower-packet ancestors (from the four natural
conditions), intersected with events present in ALL eight full baseline fields,
excluding A/X/0. Record original and final panel sizes. Use the same fixed panel
for every cell, full/frozen computation and time control; no outcome filtering.

For each B and cell let d(g,t)=unmasked logit−full masked-query logit. Also
compute d_F(g,t) with that cell's baseline lower states frozen during top masks,
using the original trained upper attention/normalization/mergers/decoder.
This is a path comparator, not a retrained shallow model.

Let G(t)=d(1,t)−d(0,t). Natural crossing C=d(1,t2)−d(0,t1), fixed-clock
admission G(t1), closed-gate time T=d(0,t2)−d(0,t1), and interaction
I=G(t2)−G(t1). Verify C=G(t1)+T+I event by event. Define the recursive residual
of each vector as its full value minus frozen counterpart. The primary vector
is I_R=I_full−I_F. Equal-amplitude controls are G_R(t1)−G_R(t0) and
G_R(t3)−G_R(t2). Per-query primary excess is mean(abs(I_R)) minus the larger
of the two control mean-absolute norms, in raw logit/readout units.

Predeclared strong temporal-recursive interaction gate, required on BOTH sets:
median excess >=.01 logit/readout, >=60% queries with excess>.01, and query
bootstrap 95% lower bound of median excess>0. Use 10,000 resamples, seed
20261015. These are practical continuation thresholds, not universal scientific
constants. Failure stops promotion of a strong Recent-K × recursive-time
mechanism; nonzero small effects remain reported. Failure is not proof of
exact equivalence or absence of all temporal mechanisms.

Also preserve full/frozen C/G/T/I vectors, their norms, full-minus-frozen
amplitude comparisons, cosine and raw/NL1 natural-vs-fixed-clock admission
distances. Do not claim attribution percentages from norm ratios. A large
natural recursive residual alone does not imply a time × gate interaction.

One fixed structural candidate for conditional Stage C is recursive sampler
fanout: count retained root-neighbor packets whose lower EVENT-ID SET changes
between t1 and t2 while root gate is held fixed, summed over gates. Compute
from sampler calls before deletion outcomes, without logits/embeddings/gradients.
Align packets by endpoint and root event ID. Ignore mere slot reordering.
Save the two gate counts. This score can use the specified hypothetical
retiming operation but no forward or deletion result. No alternate property
search if it is constant or fails.

## Stage B: bounded exact oracle of failed reversals

Use all same 100+100 examined queries and their fixed original path-direction
panels. Reuse the deterministic generator's at most64 valid-slot permutations,
three <=2% replacement-gap-norm calipers, >=5% weighted-Value-vector change,
and >=half-valid-slots-moved constraint. Require native calipers at both inside
times. Preserve contents/lag multiset and event-ID-coherent assignment under
deletion. No threshold relaxation. The original up-to8 tested candidates are
marked separately from additional candidates in this frozen64 candidate pool.
Use the previously locked input-geometry prefilter for all64 candidates, then
recheck native norm calipers at both times. The >=5% weighted vector constraint
is defined at crossing_inside, as in the prior selection; do not silently add a
second-time direction threshold or rescue initially ineligible candidates.

For EVERY eligible candidate and EVERY original panel B, compute exact updated
local states and trained upper replay; these are outcome calculations, NOT
forecasts. Recomposition identity must be validated against native full masked
queries before trusting the oracle. Outside responses remain original. Record
new recursive residual R=C−C_F and full signed/absolute effects separately.

Report nested capabilities, never as predictive accuracy:
0. Original locked candidate+B success (repeat exactly).
1. Any original-tested candidate reversing the original locked B.
2. Any original-tested candidate reversing any original panel B.
3. Any eligible frozen-pool candidate reversing any original panel B.
An actual reversal requires both original/rebound residual magnitudes >=.01
and opposite signs. For originally predicted flips, also report corresponding
success with the two expected signs. Keep original-neutral/wrong-sign cases;
do not replace cases or turn oracle discovery into a held-out prediction.

Also mark control-qualified reversals: the residual shift mean-absolute scalar
minus the larger organization-induced outside/inside noncrossing time-control
shift >=.01. Outside organization effect is zero by construction; use the
inside_control organization shift minus crossing_inside organization shift.
Selected oracle example per case maximizes min(abs(originalR),abs(reboundR))
among actual flips, ties by permutation index then event ID; if none, maximize
actual residual shift. This selection is explicitly outcome informed. Native
full deletion, coherent joint-null, and matching are rechecked for the selected
example at all four conditions, including unsuccessful cases.

The oracle upper bound concerns this finite norm-matched activation-rebinding
family only. Low oracle reversal frequency does not establish impossibility
under arbitrary historical interventions. A high frequency diagnoses opportunity
missed by previous selection/approximation; it does not establish why selection
failed or a new temporal-specific mechanism.

## Conditional Stage C: new-query prediction only if justified

Proceed only if Stage A's strong gate passes on BOTH datasets. Freeze the fanout
score, positive direction, and development median split before new outcomes.
Require >=20 development queries in each split per dataset and nonconstant
score; otherwise record the fixed property as unsupported and stop. Select next
100 contexts per dataset by the original structure-only SHA256 order excluding
all old dataset selection contexts AND targets. Freeze selection/features/split
before any new outcome. No parameter fitting, property or orientation search.

Repeat all eight cells and fixed excess endpoint on those new queries. The
property continuation gate requires Spearman rho>=.30, query-bootstrap lower
CI>0 and high-minus-low median excess lower CI>0 on BOTH new sets, as well as
replication of Stage A's strong interaction gate. If Stage A fails, skip Stage C
and report why; never burn a new holdout to rescue a weak interaction claim.

## Implementation, integrity and budget

New dedicated modules; do not modify archived source files. All51 prior tests
remain applicable. Add meaningful tests for forced root state+top consistency,
strict visibility, no-backfill, natural diagonal masked equivalence, exact local
recomposition and gate/clock arithmetic. At every cell baseline replay error
<=1e-6, masked local recomposition/native error<=1e-5; natural diagonal versus
prior native profiles<=1e-5; joint-null<=1e-5. No numeric tolerance amendments.

Smoke2 per dataset per stage; keep them in complete100. Save selection locks,
source/asset/protocol hashes and exact source archives BEFORE new labels;
environment, commands, Slurm logs/accounting, raw vectors, all oracle candidates,
gate decisions and independent arithmetic audit. Source changes after locking
must be rejected; preserve failed attempts with reasons.

Budget Stage A+B: four single-compute-thread CPU jobs (one per dataset/stage),
<=60 minutes each; no GPU, training or architecture sweep. Optional Stage C:
two additional <=60-minute single-thread jobs. Candidate meanings and gates
are frozen here; aggressive means a falsifiable decision, not adaptive scoring.
