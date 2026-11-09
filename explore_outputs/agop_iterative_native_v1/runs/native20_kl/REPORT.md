# Native MemExplainer KL evaluation

Primary metric: KL(original || selected), in nats; lower is better. The original MemExplainer probability clipping and normalization are used. AGOP replay acceptance and random best-of-budget selection now also use this KL. The previous probability-acceptance run remains preserved in ../native20.

Same 20 consecutive targets, full native candidate pools (8–98 events), keep3, checkpoint, original memory replay and unchanged neighbor lookup. AGOP remains logit wrt pre-encoder features. Its proposal surrogate remains squared affine-logit residual; only actual replay acceptance and reporting prioritize native KL.

| Method | Mean native KL ↓ | Secondary probability error (pp) |
| --- | ---: | ---: |
| Native MemExplainer (exact solver) | 0.06478931 | 10.8070 |
| One-round AGOP +8 | 0.02083419 | 4.5926 |
| Iterative AGOP (4 rounds) | 0.00830003 | 1.9888 |
| Frozen AGOP (4 rounds) | 0.00400191 | 1.5559 |
| Random8, KL-best | 0.02509886 | 5.1513 |
| Random, matched selection probes | 0.01332126 | 3.2013 |
| Random, matched all required replays | 0.00635597 | 1.8313 |

## Paired KL comparison

Gain = comparator KL minus iterative AGOP KL. Positive favors iterative AGOP. 95% intervals resample 10 source-node clusters with 10,000 bootstrap draws. These intervals condition on the saved random panels.

| Comparator | Mean KL gain | Cluster 95% interval | Wins / ties / losses |
| --- | ---: | --- | --- |
| Native MemExplainer (exact solver) | +0.05648929 | [+0.01922813, +0.10191764] | 20 / 0 / 0 |
| One-round AGOP +8 | +0.01253416 | [+0.00348816, +0.02371454] | 15 / 5 / 0 |
| Frozen AGOP (4 rounds) | -0.00429812 | [-0.01221945, +0.00065201] | 3 / 10 / 7 |
| Random8, KL-best | +0.01679883 | [+0.00306173, +0.03507325] | 19 / 0 / 1 |
| Random, matched selection probes | +0.00502123 | [+0.00035276, +0.01170733] | 18 / 0 / 2 |
| Random, matched all required replays | -0.00194406 | [-0.00580952, +0.00070340] | 17 / 0 / 3 |

## Protocol and accounting

- Every distinct AGOP round winner and native MemExplainer selection was checked by executing the original selected-history evaluator body verbatim. Every proposed candidate is checked independently against saved replay logits during audit.
- MemExplainer native signed attributions and cardinality KL objective are preserved. MOSEK is unavailable; exact enumeration substitutes for the solver. This is not an untouched full-script reproduction. The pilot uses 20 targets and keep3.
- Old actual replay features/logits are reused only for matching histories; new histories and all gradient contexts are physically replayed. Cache parity and finite differences are checked. Logical replay budgets charge cached required histories. Warm-cache timing does not establish a speed advantage.
- Random panels are opened after selections are sealed. Random8 reports expected minimum native KL of eight distinct uniform draws from each panel, not the minimum of the full panel. At least 512 subsets are sampled, or the whole pool if smaller. Estimates retain Monte Carlo uncertainty. Total-budget matching includes calibration and search histories; gradient backward passes remain additional cost.
- The existing native-trained checkpoint has validation AP 0.7867 and test AP 0.7557; its training became unstable after the early best epoch. These are training-prefix explanation targets, not held-out model-test cases. No paper-level reproduction or generalization claim is made.

| AGOP method | Mean selection probes | Mean logical replays | Mean gradients |
| --- | ---: | ---: | ---: |
| One-round AGOP +8 | 8.00 | 44.55 | 5.00 |
| Iterative AGOP (4 rounds) | 31.95 | 142.90 | 15.00 |
| Frozen AGOP (4 rounds) | 31.95 | 145.05 | 5.00 |

Completed 160 round audits and 1278 independent dense probe rescoring checks. Physical selector replays: 400; cached required histories: 5359. Warm-cache comparison and literal evaluation took 55.5s; shared preparation is reused from the original run.

Files: SUMMARY.json, PAIRED.json, per_case.csv, AUDIT.json, INDEPENDENT_AUDIT.json, MANIFEST.json, comparison/*/SELECTIONS.json and original_evaluation_body.py.txt.
