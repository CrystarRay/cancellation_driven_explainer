# AGOP event selection: exact small-panel feasibility pilot

Frozen before native panel outcomes are measured. This is candidate-only work
authorized by the researcher's agreement to the history-compression proposal.
It is not a SOTA comparison, full-history compression, or a speed experiment.

## Anchor and scope

- Anchor: `a992fd29c32f3b3c040c8c67c771d6f3d9c29e53`, isolated `old-camel` worktree.
- Frozen Wikipedia TGAT: `configs/wikipedia.yaml`, 2 layers, recent-10,
  checkpoint SHA256 `51d30740236340bcd5d3a755e790022661cdcd5548357b724121bc06e4a9a4dc`.
- Reuse the four local assets from the main checkout read-only; verify them
  against `LOCAL_ARTIFACTS.json`. No model training or backbone edits.
- 20 targets sampled from the last 15% of chronological events with seed
  20261027; require at least 8 distinct root events using structure only.
  No claim that targets are unseen in all historical repository experiments.
- For each query select 8 root-neighborhood event IDs at evenly spaced ranks
  in timestamp/ID order. All other receptive-field events remain available.
  Removing an event removes every occurrence of that ID, including recursion.
- Native preserve-list semantics: sample recent-K, filter, compact, pad, no
  backfill. All-preserved prediction must match unmodified prediction (1e-6).
- Retain exactly k=2,4,6 of the panel's 8 events. This compresses a conditional
  event panel, not the entire receptive field.

## AGOP definition and candidate

The existing TGAT weight argument is an additive attention-logit bias, not a
deletion gate. Do not reinterpret its derivative as a native event gate.
Instead tabulate the 256 native logits f(b), b in {0,1}^8, and define the exact
multilinear extension F(m)=E[f(B)], B_i independently Bernoulli(m_i).
F agrees with native deletion at every binary vertex. Its gradients describe
the stochastic-history expected logit, not the unsmoothed TGAT computation.

Draw 32 contexts uniformly from [0.1,0.9]^8, independently per query: first 16
estimate M=mean(grad F grad F^T); last 16 assess gradient energy captured by its
top eigenvectors. Coordinates are aligned within a query, never across queries.
Report rank for 90% training energy, top-2 energy, participation effective rank,
and held-out top-2 gradient energy. A single-context outer product is rank 1 by
construction. No Hessian or nonlinear-interaction interpretation is asserted.

For a retained subset S let d_i=1[i not in S]. Exhaustively choose S minimizing
d^T M d. This local sensitivity criterion is only a candidate proxy for finite
deletion; evaluate selected sets with native predictions. Ties use bitmask order.
No hyperparameter or version selection after results. The rank-2 truncation is
a predefined diagnostic, not a replacement chosen after evaluation.

## Controls, metrics and budgets

- Random: mean over 32 independent uniform subsets, no best-of search.
- Recent: latest k panel events.
- Gradient magnitude: retain top-k |grad F(1)|.
- Gradient joint: same exhaustive subset search using grad F(1)grad F(1)^T;
  this controls for signed cancellation and joint search without averaging.
- AGOP diagonal: same subset search with diag(M).
- AGOP full: same subset search with M.
- AGOP rank-2: same subset search with top-2 truncation of M.
- Native oracle: best subset in the complete table, reported only as an
  unattainable diagnostic upper bound, never as a competitor.

Primary metric: absolute deviation from the full-panel logit, lower is better,
at k=4. Secondary: absolute probability deviation (percentage points), original
decision agreement, k=2/6, and oracle gap. A matching decision alone is weak
evidence for saturated predictions. Report all per-query outcomes.

The feasibility gate requires mean error reductions against BOTH AGOP diagonal
and Gradient joint, with BOTH paired query-bootstrap 95% intervals above zero
(5000 resamples, seed 20261027). No multiplicity-adjusted confirmatory claim.
The same targets compare all k; no independent scientific holdout is claimed.
Held-out contexts test gradient-subspace stability only, not unseen logits.

All methods may share the same expensive 256-forward lookup table; report this
common oracle estimation cost, plus selection time and gradient computations.
The table contains evaluation vertices, including ultimately selected sets:
this is a transductive exact-estimator feasibility experiment, not a blind or
deployable efficient comparison. Selection functions receive gradients and
matrices only, not the native error table. No test-outcome-guided selection.
Max 20 queries, 5120 table forwards, 32 expectation gradients per query, 32
random draws per k, and a 20-minute native-evaluation wall-time ceiling. Audit
every distinct selected subset with a separately loaded frozen model; report
audit calls separately. Keep any partial/failed run artifacts.

## Source-backed idea and interpretation

- Researcher's idea: use AGOP for event selection. Candidate hypothesis:
  averaging sensitivities across history contexts yields useful event geometry
  beyond per-event sensitivity and one-context signed selection.
- AGOP source: https://arxiv.org/abs/2402.13728 (average input-gradient outer
  products; does not establish discrete deletion fidelity).
- Adjacent attribution: https://arxiv.org/abs/2605.12816 (AGOP-weighted image
  attribution). Adjacent instance identification:
  https://proceedings.mlr.press/v306/cao26af.html . These sources were resolved
  in the preceding discussion; this is a bounded seed contrast, not a novelty
  survey or paper reproduction.
- Candidate priority: one full-matrix candidate; low patch surface, no training,
  exact native audit, bounded estimator cost. Main scientific risks: local-to-
  finite gap, smoothing dependence, retained background, and small-panel scope.
- A positive result motivates a prospective scalable estimator study. A
  negative result separates low-dimensional sensitivity from selection utility;
  do not automatically run new variants or expand the benchmark.
