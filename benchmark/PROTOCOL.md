# Cancellation-explainer benchmark protocol (fixed 2026-10-20, before any held-out evaluation)

## Scope
Four settings (TGAT/TGN x Wikipedia/Reddit) x four explanation types (factual/counterfactual x
existing/non-existing). Headline sparsity phi = 0.2; also phi = 0.1 for CF/existing; final round
sweeps phi in {0.1..0.5}.

## Shared host (all methods)
- Native QIEA-TGX model code, data, checkpoints and target handling (commit 8793d95, artifacts-v1,
  SHA-256 verified). Dropout 0, TGN memory frozen (`forbidden_memory_update=True`), CPU.
- Candidate set Ec: native `PGExplainerExt._initialize` (1- and 2-hop events, 10 most recent per
  node, |Ec| <= 220). Non-existing targets overwrite event row idx-1 exactly as the native runners do.
- Deletion/keep semantics: native `edge_idx_preserve_list` (filter after recent-K, compact, no backfill).
- f(Gc) = model probability with all candidates kept (identical to the native no-filter value; checked
  for every case, max error recorded in plans_lock.json).
- Fidelity (QIEA-TGX(+) definition, probability units; x100 = pp):
  factual 1(Y=1)(f(Ge)-f(Gc)) + 1(Y=0)(f(Gc)-f(Ge)); counterfactual 1(Y=1)(f(Gc)-f(Gc\Ge)) + 1(Y=0)(f(Gc\Ge)-f(Gc)).
  Y = existed because every target is predicted correctly (asserted).
- Every reported number is a fresh-process, freshly-loaded-model replay of the saved explanation set.

## Targets and splits
- Held-out: the 100 native QIEA target rows per type and setting, except CF/existing where rows 1-20
  (already inspected by earlier project work) are development data -> 80 held-out rows. Held-out case
  digests are locked in `plans_lock.json` before any candidate method is evaluated on them; the runner
  refuses held-out evaluation if a plan's digest differs from the lock.
- Development: CF/existing rows 1-20, plus 30 seeded targets per type and setting drawn with a replica of
  the native generator (`create_targets.py`: index >= 10000, correct prediction, non-empty Ec), disjoint
  from every native target of that dataset.
- Disclosure: the TGAT factual/existing native lists were used by the earlier signed-pair study
  (6-event pools, pair deletions; different protocol). No tuning in this benchmark uses held-out rows.

## Baselines (search code unmodified)
- QIEA-TGX (native repo, func_index=1 "ob_half", hard-coded H=0.01), QIEA-TGX (QIEA-TGX+ repo base:
  func_index=0 "ob_hops", H=0.1, thetaQ=0.01pi, L=500), QIEA-TGX+ (pinned 9fc1e74, paper defaults),
  GA-TGX, GreeDy, Random (best of 500), PGExplainer, T-GNNExplainer (500 rollouts), CoDy (CF only,
  temporal policy, max_steps 200, floor-cap adapter).
- Native caps: QIEA/GA/Random/CoDy floor(phi*N); GreeDy/PGExplainer round(phi*N) (disclosed; violations
  of the floor cap are counted per method). Random samples sizes with an exclusive upper bound (native).
- Hop tables are passed to QIEA/GA from the plan (identical to the native hop files for native targets).
- T-GNNExplainer: the native evaluator selects a tree node from reconstructed node values; we keep that
  selection (including its decreasing-branch rule) and report the true replayed fidelity of that node's
  coalition. A "best evaluated node within the floor cap" variant is reported separately as a stronger
  comparator.
- TempME / TGNNSHAP: only if their native interfaces run on this host; otherwise reported as not run.

## Our method and ablation
Every candidate ships with a matched ablation: same search, same budgets, cancellation component
replaced by a non-cancellation scorer. At most 500 full model forward passes per target (including
f(Gc)); partial and surrogate computations are counted separately; wall-clock recorded. If our method
uses more wall-clock than QIEA-TGX+, QIEA-TGX+ is re-run with a matched wall-clock budget.

## Win criterion (per setting x type, held-out only)
1. mean fidelity above every baseline mean; 2. paired query bootstrap (10,000 resamples) 95% CI for
ours - best baseline excludes 0; 3. full method beats its cancellation ablation. All cells reported.
