# Iterative AGOP under native MemExplainer evaluation

Completed 20 consecutive native targets, keeping three events (capped only if fewer exist).
Candidate counts: min / mean / max = 8 / 35.55 / 98. No top-eight prefilter.

Iterative AGOP's mean probability-error gain over native MemExplainer is +8.8182 percentage points; its gain over frozen-AGOP iteration is -0.4329 points. Positive gains favor iterative AGOP. Additional search and refitting are distinct comparisons.

Lower error and KL are better. Probability errors are percentage points; KL is in nats.

| Method | Mean probability error (pp) | Mean KL(original || selected) |
| --- | ---: | ---: |
| Native MemExplainer (exact solver) | 10.8070 | 0.064789 |
| One-round AGOP +8 | 4.5926 | 0.020834 |
| Iterative AGOP (up to 4 rounds) | 1.9888 | 0.008300 |
| Frozen AGOP (up to 4 rounds) | 1.5559 | 0.004002 |
| Random8 | 5.1223 | 0.025448 |
| Random, matched selection probes | 3.1727 | 0.013513 |
| Random, matched all replay calls | 1.8016 | 0.006615 |

## Paired comparison

Gain = comparator error minus iterative-AGOP error. Positive favors iterative AGOP. Bootstrap resamples source-node clusters, preserving repeated targets from the same source. The shared training prefix/checkpoint still limits generalization.

| Comparator | Mean gain (pp) | Source-cluster 95% interval | Wins / ties / losses |
| --- | ---: | --- | --- |
| Native MemExplainer (exact solver) | +8.8182 | [+4.9455, +13.2563] | 20 / 0 / 0 |
| One-round AGOP +8 | +2.6037 | [+1.1238, +5.0311] | 15 / 5 / 0 |
| Frozen AGOP (up to 4 rounds) | -0.4329 | [-1.2748, +0.1486] | 3 / 10 / 7 |
| Random8 | +3.1335 | [+1.1379, +5.7640] | 19 / 0 / 1 |
| Random, matched selection probes | +1.1839 | [+0.1668, +2.6275] | 17 / 0 / 3 |
| Random, matched all replay calls | -0.1872 | [-0.5634, +0.1323] | 14 / 0 / 6 |

## What is native, and what is adapted

- Original Wikipedia explanation data loader, train-data neighbor finder, 100 warm-up batches of 100 events, tracing from batch zero, depth-5 attribution, and no child pruning.
- Original native topology/memory/decoder attribution body; original padding-event removal. Both methods receive the entire native attribution support. AGOP sees event IDs, not LRP scores.
- Original selected-history evaluation body is executed verbatim for the MemExplainer selection and every distinct AGOP round winner. It resets memory, replays selected events within the original batches, and keeps the original neighbor finder. Target-batch events are not moved into historical replay.
- The original integer optimization requires MOSEK, unavailable here. Exhaustive enumeration solves the identical cardinality-constrained signed-logit KL objective globally. Objective agreement is checked against the original expression. This is an optimizer substitution, not an untouched end-to-end script run.
- The bounded pilot uses 20 targets instead of the configuration’s 500 and supported given-number budget 3 instead of sweeping 1–5. Unchanged-message attribution is memoized using the previously qualified adapter and checked against full native execution.
- The existing checkpoint was trained by the native script (validation AP 0.7867, test AP 0.7557), but its training run became unstable after the early best epoch. No retraining or paper-level model-performance reproduction is claimed.

## Compute and random controls

| Method | Mean selection probes | Mean total native replays | Mean gradients | Mean seconds |
| --- | ---: | ---: | ---: | ---: |
| One-round AGOP +8 | 8.00 | 44.55 | 5.00 | 6.85 |
| Iterative AGOP (up to 4 rounds) | 31.95 | 142.90 | 15.00 | 9.51 |
| Frozen AGOP (up to 4 rounds) | 31.95 | 145.05 | 5.00 | 9.54 |

Shared native preparation: 54.5s. Comparison including random controls and literal native audits: 579.5s. Peak comparison RSS: 1278.9 MiB.

Per-method times include derivative checks and factor serialization. Native attribution preparation supplies the common pool and is reported separately. Total replay budgets charge calibration and search; backward passes remain extra. No matched-runtime claim.

Random8 is the expected best of eight distinct subsets from a uniform sampled panel. Panels contain at least 512 subsets (or the entire smaller pool) and are enlarged if needed for the matched-budget control. Averaging over panel sampling gives the full-pool random-search expectation; finite panels retain Monte Carlo uncertainty. Their outcomes are opened only after method selections are sealed. No panel minimum is called an oracle.

The cluster-bootstrap intervals condition on the saved random panels; they do not separately propagate Monte Carlo panel uncertainty.

## Scope and audit

There are 10 distinct source-node clusters in this prefix. These consecutive native targets are training-prefix explanation cases, not held-out model-test examples. They were not selected by favorable explanation outcomes. They must not be pooled with or directly ranked against the earlier 18 restricted-pool cases.

Native replay/capture parity, full-pool exact optimizer checks, feature-gradient finite differences, full-versus-memoized warm-up, dense-feature rescoring, source hashes and frozen-gradient invariance passed. The standalone literal evaluator, source/case locks, native attributions, factor files and random panels are preserved.

Maximum native attribution versus decoder logit discrepancy: 8.882e-15. Maximum contribution-conservation residual including padding: 2.682e-12. The native method removes padding-event relevance before selecting; this rule is preserved.

Files: `per_case.csv`, `PAIRED.json`, `AUDIT.json`, `INDEPENDENT_AUDIT.json`, `MANIFEST.json`, `native/*.json`, `comparison/*/SELECTIONS.json`, and `original_evaluation_body.py.txt`.
