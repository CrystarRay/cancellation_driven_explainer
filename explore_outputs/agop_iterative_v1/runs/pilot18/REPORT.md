# Iterative pre-encoder/logit AGOP: 18-case pilot

Lower absolute probability error is better. All error columns below are percentage points.

| Method | Development (9) | Previously inspected validation (9) | All (18) |
| --- | ---: | ---: | ---: |
| AGOP initial subset | 28.190 | 28.671 | 28.430 |
| Original AGOP +8 (round 1) | 26.231 | 25.224 | 25.728 |
| Refitted AGOP, round 2 | 21.651 | 24.850 | 23.250 |
| Refitted AGOP, round 3 | 21.651 | 24.850 | 23.250 |
| Refitted AGOP, round 4 | 21.505 | 24.850 | 23.177 |
| Frozen AGOP, round 4 | 21.651 | 25.142 | 23.397 |
| MemExplainer, restricted pool | 34.489 | 35.375 | 34.932 |
| MemExplainer +8 | 29.850 | 28.134 | 28.992 |
| Random8 (expected best) | 26.089 | 27.917 | 27.003 |
| Exhaustive keep3 oracle | 21.505 | 24.850 | 23.177 |
| Random, matched selection probes | 22.242 | 25.409 | 23.825 |
| Random, matched total replay calls | 21.544 | 24.963 | 23.254 |

## Does refitting add value?

Paired gain = comparator error − refitted round-4 error; positive favors refitting.
Intervals resample queries and are descriptive, not independent-data confirmation.

| Comparator | All-case gain (pp) | Paired 95% interval | Wins / ties / losses |
| --- | ---: | --- | --- |
| Original AGOP +8 (round 1) | +2.550 | [+0.463, +5.598] | 6 / 12 / 0 |
| Frozen AGOP, round 4 | +0.219 | [+0.000, +0.584] | 2 / 16 / 0 |
| MemExplainer, restricted pool | +11.754 | [+6.635, +17.401] | 17 / 1 / 0 |
| MemExplainer +8 | +5.815 | [+2.414, +9.988] | 11 / 7 / 0 |
| Random8 (expected best) | +3.826 | [+2.307, +5.524] | 18 / 0 / 0 |
| Random, matched selection probes | +0.648 | [+0.315, +1.046] | 15 / 3 / 0 |
| Random, matched total replay calls | +0.076 | [+0.013, +0.172] | 13 / 5 / 0 |

## Compute and implementation

| Method | Mean selection probes | Mean total unique native replays | Mean gradients | Mean seconds |
| --- | ---: | ---: | ---: | ---: |
| Original AGOP +8 (round 1) | 8.00 | 17.00 | 5.00 | 0.56 |
| Refitted AGOP, round 2 | 16.00 | 33.00 | 10.00 | 0.98 |
| Refitted AGOP, round 3 | 24.00 | 43.22 | 11.67 | 1.24 |
| Refitted AGOP, round 4 | 31.56 | 50.78 | 11.67 | 1.44 |
| Frozen AGOP, round 4 | 31.56 | 50.56 | 5.00 | 1.40 |

Full-run wall time: 70.1s; peak RSS: 1927.8 MiB.

Later refitted metrics' Frobenius cosine to the initial AGOP: mean 0.8022, minimum 0.4588.

Round one reproduces every saved parent score and proposal. Each new center uses native replay to recapture pre-encoder features, rebuild removal/reinsertion feature differences, and recompute logit gradients. The original full-history target is fixed. All methods keep three of the same eight events. Full feature AGOP factors are saved in each round NPZ.

The frozen control refreshes the local feature mapping but retains the original gradient contexts/tangents. Both iterative methods use at most eight new selection probes per round and retain the best actual outcome. Thus non-increasing error within a method is guaranteed by acceptance and is not itself evidence that its surrogate improves.

Random8 is the exact expected minimum over eight uniformly sampled distinct subsets. Matched-random controls use each case’s actual probe or total replay count, capped at 56 possible keep3 subsets. Mapping/gradient-context replays count toward total cost; backward and derivative-audit work remain additional costs. Per-method times include numerical qualification and factor saving, exclude host construction and prior attribution generation, and are not optimized-runtime claims.

## Audit and scope

- All native-cut parity, directional finite differences, original-round reproduction, independent selected-history replays, source hashes, saved-feature rescoring and best-incumbent checks passed.
- Selectors do not open exhaustive outcomes. Selections are hashed before that cache is opened for random/oracle calculations and replay verification.
- MemExplainer uses the original native contributions restricted to this fixed pool and the original signed-contribution subset objective. Its +8 control receives the original eight replay proposals. Neither baseline is an unrestricted new MemExplainer run.
- The 18 queries, single checkpoint and three overlapping historical cutoffs have already been studied. The old validation label is retained for provenance; this is exploratory reuse, not fresh holdout confirmation. The candidate pool is small and sparse replay from zero already differs materially from complete history.

See `per_case.csv`, `PAIRED.json`, `AUDIT.json`, `INDEPENDENT_AUDIT.json`, `MANIFEST.json` and per-case `SELECTIONS.json`/factor files.
