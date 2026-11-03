# Mean-orthogonal memory geometry: frozen diagnostic protocol

Status: specified before new gradient or response outcomes. This is a bounded
mechanism diagnostic authorized by the user's agreement to investigate geometry
beyond the mean gradient. It does not train or rank an event selector.

## Question and anchor

Does a learned subspace orthogonal to the signed mean gradient explain real
prediction responses on held-out partner queries, beyond a random subspace of
the same dimension? Does it also exceed the best single AGOP direction?

Use the frozen native one-layer graph-sum Wikipedia TGN from
`../agop_mem_native_v1/frozen_model.pth`, ordinary float64 autograd and unmodified
native forward/state updates. No attention gradient patch, LRP, training or
checkpoint selection. Existing native caches provide a separately labelled
exploratory diagnostic: they average neighbour contexts for an existing query,
whereas the new experiment averages different partners at a fixed full-history
state. These are different distributions, not a direct replication.

## Cases fixed from structure only

- Replay rows [0,140000) from zero memory with full native forward/update,
  original batches of100; freeze effective memory and original neighbour index.
- Query time is the final prefix timestamp plus1. No later event is used.
- Select20 distinct source nodes, seed2026110107, active in the last2000 rows,
  with at least8 distinct past destination partners. Exclude all20 prior native
  comparison source anchors and the five earlier geometry anchors.
- Each anchor has64 fit and64 held-out, disjoint partner IDs. Each split has
  min(16,floor(number of historical partners/2)) historical partners; remaining
  partners are sampled without replacement from previously observed destination
  nodes that have never interacted with this anchor. Same sampling rule for
  fit and held-out. Unobserved partners are not asserted to be negative labels.
- Input coordinates are this anchor's current172-dimensional memory. All other
  memories, query time, weights and neighbour reads stay fixed. This measures
  present-time local sensitivity; it does not identify a recurrent future-memory
  mechanism or an event's total effect.

## Fit and controls

Fit gradients g on64 fit queries. A=mean(g g^T); mu=mean(g); u=mu/||mu||.
Construct P=I-u u^T and B=P A P. This removes the whole mean direction, so
same-direction sign or amplitude cancellation cannot by itself produce B.
When mean norm<=1e-12 record the case and use the leading fit AGOP direction
as an explicit conservative fallback; do not drop the case.

Main learned residual is the top7 directions of B. Main control is7 random
orthonormal directions in the same mean-orthogonal complement, four fixed
seeds per node. Eight dimensions for mean+residual and mean+random are a
prespecified common budget, not an estimate of intrinsic dimension.

Additional controls: mean direction alone; top1 AGOP; top8 AGOP; top8 diagonal
AGOP coordinates. Report both rank1 and rank8 results rather than treating
different ranks as a fair head-to-head. Record spectrum, effective rank,
mean-orthogonal energy, and numerical ranks. Freeze all bases before computing
held-out gradients or responses. Test outcomes never choose rank or directions.

## Held-out evaluation and actual interventions

- Held-out gradient energy captured by each subspace, per node then equal node
  average. Primary comparison: mean+residual7 versus mean+random7 at rank8.
  Also report residual7 and random7 alone to isolate nonmean directions.
- Every fitted basis direction receives positive and negative perturbations of
  size0.001 and0.01 times max(||anchor memory||,1). Every control gets exactly
  the same L2 magnitude. Four random subspaces are averaged, not counted as
  extra independent nodes. Reuse the same mean-direction response in unions.
- Evaluate64 held-out partners by the unmodified native model, keeping
  neighbours fixed. Record one-sided logit/probability changes, symmetric
  derivative and even nonlinear component. Actual response energy is mean
  squared logit change divided by perturbation magnitude squared, averaged
  over signs, partners and directions. This is sensitivity, not accuracy.
- Primary actual-response contrast is residual7 versus random-complement7 at
  relative magnitude0.001;0.01 tests finite-perturbation robustness. Secondary
  matched rank8 contrasts use mean+residual7 versus mean+random7.
- Report actual/fit-predicted energy and actual/held-out-gradient-predicted
  energy. The former includes distribution estimation error; the latter tests
  local linearity. Show individual nodes and absolute scales as well as ratios.
- Gradient qualification: three fixed random directions per node, three fixed
  held-out partners, central differences at relative steps1e-5 and3e-6.
  Tolerance1e-7+0.005*max(|AD|,|FD1|,|FD2|). Retain and report all failures;
  no outcome-based node/direction removal. Verify batched versus scalar
  predictions and zero perturbations. Check orthogonality and P A P identities.

## Reporting and decision

The evidence supports extra geometry only if held-out concentration beyond the
mean also yields real responses under equal-norm perturbations. Compare to
top1 AGOP to distinguish a poorly chosen mean direction from multiple useful
directions. A covariance matrix alone is not proof of multiple directions.
Use paired per-node differences, wins/ties/losses and a descriptive node
bootstrap (5000 draws). One checkpoint, one timepoint and shared graph do not
constitute independent training replications; no population significance claim.

No event ranking/selection, MemExplainer fidelity comparison, task accuracy,
memory compression claim, temporal prediction claim or novelty claim is made.
The probes are synthetic state interventions and need not be reachable by
natural event histories. All cases and failures remain in artifacts.

Compute cap: CPU30minutes, RSS16GiB, no GPU; no expansion based on outcomes.
Parent outputs remain read-only. Save protocol/source/case/fit locks, raw
gradients and responses, full tables, figure, audits and limitations here.
