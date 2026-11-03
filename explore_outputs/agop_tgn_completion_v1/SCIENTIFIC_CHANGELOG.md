# Scientific change log

- User explicitly requested all currently discussed methods on TGN and a full
  TGAT/TGN table. Kept the existing20 queries/dataset,9 methods,seeds/checkpoints,
  candidate histories and evaluator. New isolated directory; prior outputs intact.
- Diagnosed native float32 masked attention: -1e10 mask additions round to1024
  spacing. False q/k derivative paths persist under vanilla autograd. Previous
  mask recentering changed predictions, so it remains unsuitable as a silent fix.
- Added a scoped backward-only correction with exact native forward identity at
  EVERY gradient point. Initial TorchFunctionMode interception failed because it
  intercepted the enclosing functional call; preserved failure and used a scoped
  Python baddbmm wrapper with guaranteed restoration instead.
- v1 freezes only rows whose output equals its fully masked constant mask. It
  passed Reddit220/220 checks, but Wikipedia134/220 (7/20 queries). Completed and
  retained the Reddit v1 run; Wikipedia stopped before importance evaluation.
- A failed Wikipedia case exposed nonzero1024 rounding bins and tied maxima.
  v2 freezes q/k derivative for all fully masked constant finite float32 rows.
  Native values/value gradients unchanged. Applied v2 to BOTH datasets; no
  per-dataset choice by method-performance results. All v1 records retained.
- v2 passed440/440 directions over40/40 query-model combinations, including
  contextual and IG points, with the existing fixed tolerance/step ladder.
  All4800 native-forward comparisons exactly matched. Five focused tests pass.
- All9 methods completed in each v2 TGN cohort. Independently reloaded unmodified
  models replay3386+5830 native deletion histories exactly. Reused prior9150 TGAT
  replays for a full-table total18366; no unnecessary rerun of completed TGAT.
- Full-table analysis initially imported a colliding older analyze module; saved
  failure log and loaded the canonical validation bootstrap source explicitly.
  No score/outcome values changed. SciPy and cached arithmetic checks pass.
- Wikipedia/TGN: single gradient has highest mean; AGOP diagonal loses to
  mean-absolute gradient on19/20 queries. Reddit/TGN: AGOP diagonal has highest
  mean but its margin over mean-absolute gradient is unresolved. No universal win.
- Cached cancellation diagnostics show mean-absolute exceeds absolute-mean on
  average across all4 cohorts; this does not explain all gains versus one gradient.
  Recency leads all12 average group-deletion points. Preserve negative findings.
- IG64 Wikipedia/TGN residual is substantial and disclosed, alongside the native
  finite-precision gradient convention, fixed memory and source batching limits.
  No official SOTA, training, geometry-novelty or optimized-IG superiority claim.
