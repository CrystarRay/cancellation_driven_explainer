# Scientific change log

- User accepted testing full-matrix AGOP for joint event selection. Continue the
  existing four-setting investigation in this isolated output directory.
- Changed the candidate selection objective from additive diagonal scores to
  the full quadratic set score, retaining every empirical cross-event entry.
  Cached gradients, model states, candidates and native removal semantics are
  unchanged. The context sample count remains 16 per seed, three fixed seeds.
- Added a single-gradient quadratic selector using the same fixed search rule.
  Its analytic optimum is also checked, so gains from joint selection need not
  be incorrectly attributed to multi-context AGOP.
- Locked four starts and at most 20 improving swaps per start before any new
  native outcome was computed. No search over optimizers or hyperparameters.
- Retained all nine earlier controls and all three deletion budgets. The new
  primary endpoint is joint removal at 25%, not the previous singleton Spearman
  metric. Two primary contrasts per setting, against diagonal and recency.
- Four controlled tests passed before plan locking. Source and cache hashes,
  code and protocol are in plan.json; every proposal is frozen across all four
  settings in selection_lock.json before evaluation.
- No training, new backward passes, model-source changes, derivative changes,
  new targets, outside-history refill or official explainer reproduction.
- Existing cohorts have already informed the research question. These results
  remain exploratory mechanism evidence, including their confidence intervals.

Execution outcomes and verification are recorded in REPORT.md, RESULTS.json,
per-setting audit.json files and the final artifact manifest. Prior runs and
failures in sibling output directories are preserved.
