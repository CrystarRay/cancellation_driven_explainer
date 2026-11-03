# Difference-of-AGOP selection: locked development experiment

The researcher explicitly asked whether differences between two AGOP matrices
can select events, then asked what to do next. This tests that proposed rule.
Freeze this protocol and code before running the new selector. The original
20-target pilot outputs were already inspected: this is development evidence,
not a prospective test or scientific preregistration.

## Definition

Reuse the frozen Wikipedia/TGAT checkpoint, native 256-vertex tables, 8-event
panels, fixed background history and first 16 gate contexts per query from
`../runs/pilot20`. No new training, targets, table measurements or context tuning.
Let F(m) be the original multilinear expected-logit function. For retained
indicator s, define F_s(m)=F(s*m), using componentwise multiplication. Compute

    g_s(m) = s * grad F(s*m)
    M_s = mean_m g_s(m) g_s(m)^T
    Delta M_s = M_ones - M_s.

This keeps all matrices in the SAME 8 event-gate coordinates. The chain-rule
factor s is essential: removed coordinates have zero derivatives, rows and
columns. AGOP is a property of the selected function, coordinates and averaging
distribution, not a matrix intrinsically owned by an event. The difference can
be indefinite and is not an AGOP or an event-interaction matrix.

Use the same 16 m values for all s. The reference is ALWAYS the original full
matrix M_ones, not the matrix at the previous greedy step. This prevents an
unannounced change from full-history preservation to incremental preservation.

## Fixed candidates

1. `delta_greedy`: start with all 8 events. For each currently retained event,
   compute the matrix after its removal. Choose the removal minimizing
   ||M_ones - M_s||_F / max(||M_ones||_F, 1e-15). Repeat down to 2 retained
   events, saving the sets at k=6,4,2. Equal scores break by integer bitmask.
2. `delta_diagonal_greedy`: identical greedy search, using only diagonals of
   both matrices and the diagonal reference norm. This isolates whether changes
   in off-diagonal sensitivity products help selection.
3. `delta_single_rank`: score event i by ||M_ones-M_without_i||_F, retain the
   top k scores without recomputation. Ties favor smaller event-coordinate IDs.
   This is the simplest leave-one-event matrix-difference importance score.

Memoize matrices within each query. Neither selection nor tie-breaking reads
native subset output errors. Matrix estimation necessarily uses the original
complete output table; this remains a transductive exact-estimator study.

## Evaluation and stopping

Keep all original baseline selections/results fixed: random-32 average, recent,
gradient magnitude, gradient joint, AGOP diagonal, AGOP full, rank-2.
Compare new rules at the same retained counts. Primary metric is mean absolute
logit deviation at k=4; secondary are k=2/6, probability deviation (percentage
points), decision agreement and matrix preservation itself. A smaller matrix
distance is not by itself evidence of a better event selector.

Report paired query-bootstrap intervals, 5000 resamples with seed 20261027,
for `delta_greedy` error reduction relative to `gradient_joint`, `agop_full`,
and `delta_diagonal_greedy`. A development signal merits fresh-target testing
only if its mean logit error is lower than both gradient_joint and agop_full
and both intervals have positive lower bounds. Do not select another candidate
as the winner of this rule after seeing results. No confirmatory claim from
these development intervals or this small, already-inspected target set.

Budget: 20 cached queries, at most 256 matrices/query, 16 exact expectation
gradients per newly estimated matrix; no new table/native search calls. Record
matrix/gradient counts and wall time. Separately load the native model and
replay every distinct set returned by the three new methods at k=2/4/6, plus
full/empty boundaries (at most 220 native calls). Original asset hashes must
match the parent plan. Require native replay error <=1e-6 and correct budgets.

Stop after this development comparison. Any failure is retained. Do not tune
norms, contexts, matrix normalizations, coordinate conventions or target panels
based on the result. Low-dimensional sensitivity does not guarantee output
preservation: outer products discard gradient sign and output levels.
