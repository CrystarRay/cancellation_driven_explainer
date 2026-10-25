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

## Final-evaluation addendum (fixed before any held-out evaluation; 2026-10-21)
Changes since the protocol above, all decided on development data only, all disclosed:
- **Compute host.** Search for every method (ours and all baselines) runs on the RTX 5060 Ti (CUDA, 2 worker
  processes, one job at a time). Plan building and every reported number (fresh-process replay) run on CPU.
- **Environment.** CPython 3.11.14 since 2026-10-21. Windows Smart App Control blocked the 3.10.19 binary.
  Package versions are identical, and replays of stored sets are bit-identical.
- **Locked method (CGS-final).** The configuration depends on the explanation type, which is known at query time:
  - CF types: phase S (packet-screened QIEA-style prior, packet-Banzhaf init, 350 forwards), then phase C (local
    search), with hop-canonical sets.
  - Factual types: phase P (packet-screened QIEA-TGX+ dynamics, 400 forwards), then phase C, with hop-canonical
    sets, bidirectional TGAT keep-mode packets and the keep-mode density residual.
  - Both: at most 500 full forwards per target, including f(Gc).
- **Ablations.**
  - Primary: the identical search with the additive scorer (net single-event effects).
  - Secondary (factual types, reported only): the context-conditioned additive scorer (a 2-hop event's effect is
    measured with a connecting 1-hop event kept).
- **Baselines.** All are natively run (unchanged search code, same GPU and worker setup): QIEA-TGX (native),
  QIEA-TGX (Plus-base), QIEA-TGX+, GA-TGX, Random, PGExplainer (floor variant), GreeDy (floor variant) and CoDy
  (CF only), all on every held-out target.
  - T-GNNExplainer (best-evaluated-node variant) runs on the first 10 held-out targets per cell only, because of its
    cost (up to 20k forwards per target). This was also the dev rule.
  - Native forward counts exceed 500 for QIEA-TGX(+), GA-TGX, GreeDy and T-GNNExplainer. The primary comparison uses
    the native runs. A truncated variant `<method>_t500` (best set evaluated within its first 500 forwards,
    floor cap) is reported alongside.
- **Wall-clock-matched QIEA-TGX+ (`qiea_plus_wc`).**
  - Time budget per target: our recorded search time on that target (post-hoc diagnostics excluded).
  - Restarts: restart 0 is the native run. Restarts k >= 1 offset every numpy reseed by 7919*k, because the official
    EA reseeds numpy with a constant inside `explainer._initialize`. The search code is untouched.
  - Score: the better of the native explanation and the best set evaluated within the budget (conservative).
- **Win criterion (per setting x type, held-out).** All four must hold:
  1. Our mean is above every baseline's mean: all full-coverage baselines, the floor variants of
     GreeDy/PGExplainer, and T-GNNExplainer on its subset.
  2. The paired query-level bootstrap 95% CI (10,000 resamples, seed 0) for ours minus the best baseline excludes 0.
  3. Ours beats the primary ablation, with a paired CI excluding 0.
  4. Criteria 1 and 2 also hold against `qiea_plus_wc`.
  The t500 variants and the secondary ablation are reported but are not part of the criterion.
- **phi sweep (secondary, reported only).** Run on the first 20 held-out targets per cell, for ours, the primary
  ablation, QIEA-TGX (native), QIEA-TGX (Plus-base) and QIEA-TGX+:
  - phi in {0.3, 0.4, 0.5} for all 16 cells;
  - phi = 0.1 for the 12 cells other than CF/existing (CF/existing phi = 0.1 is part of the main evaluation).
- **Known nondeterminism.** GPU search is not bit-reproducible across processes. 28 of 744 dev QIEA-TGX+ re-runs
  returned a different near-tied set. Replay (CPU) is deterministic.

## Addendum (2026-10-23): wave 5 and the second held-out set

- **Held-out v1 is spent.** It was evaluated once by the locked CGS-final (run 2db4ce3f, verifier PASS: 12/16 phi=0.2
  cells + 4/4 CF/existing phi=0.1) and reported. Afterwards the user asked to keep improving the method.
- **Held-out v2.**
  - Drawn: 100 targets per type and setting from the seeded replica of the native generator (seeds 20261023+131*i).
    It excludes every native target and every target already in any plan.
  - Built: run d2eb845a. All targets predicted correctly; identity error 0.
  - Locked: plans_h2/ + plans_h2_lock.json, commit b28556e, before any wave-5 run. It is evaluated exactly once, by
    the final of the method locked at the end of wave 5.
- **Development data in wave 5.** The dev split plus the spent held-out v1 split (disclosed). Baselines and the
  wall-clock comparator on v1 come from run 2db4ce3f. Their wall-clock budgets used CGS-final's longer search times,
  so the v1 wall-clock comparisons in wave 5 are conservative (generous to QIEA-TGX+).
- **Harness changes (no baseline search code touched):**
  - Shard files of non-dev splits carry the split name. A node running the same variant/cell/phi on dev and v1
    overwrote dev shards; this happened once, in W5h, where the dev phi=0.2 records were lost.
  - The wall-clock comparator logs restart start times and its in-cap improvement trace.
  - final_report.py takes the variant names as arguments.
- **The final on held-out v2** uses the same protocol, baselines, caps, budget, statistics and win criterion as the v1
  final.

## Addendum (2026-10-25): wave-5 final outcome, comparator re-run, and the third held-out set

- **Wave-5 final.** The final on held-out v2 (run 1efd2a62, resumed from 76a78518 after a power-off) gave 14/16 phi=0.2
  cells + 4/4 CF/existing phi=0.1 for CGS-W5.
- **Comparator re-run (one cell).** In TGN-Wiki CF/existing the wall-clock-matched QIEA-TGX+ ran 3.35x slower than native
  QIEA-TGX+ (co-load), so it barely restarted. It was re-run alone (run 2d7ec644) with the same per-case budgets, and the
  reported table uses the re-run.
  - Original margin: +0.0477 [+0.0294, +0.0691].
  - Re-run margin: +0.0221 [+0.0121, +0.0344]. Still a win.
  - Verifier: CONCERNS on the original, PASS on the amended claim.
- **Held-out v2 is now spent.** Its failure cases were analysed for wave 6.
- **Held-out v3** (split heldout3, plans_h3/ + plans_h3_lock.json) is drawn like v2, with seeds 20261025 + 131 i.
  - It excludes all native targets, plans/ and plans_h2/.
  - It is locked before any wave-6 run and evaluated once by the wave-6 final.
- **Development data in wave 6:** dev + spent v1 + spent v2.
