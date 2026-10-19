# Native deletion counterfactual matrix

Cohort: confirmation; candidate: corrected. Ten fixed cases per cell.
Metric: 100*(p_full-p_deleted), probability percentage points, higher better.

| Dataset | Backbone | Ours | QIEA native | GreeDy native | CoDy adapter | Random native |
|---|---|---:|---:|---:|---:|---:|
| wikipedia | TGAT | 22.5676 | 30.8664 | 23.6275 | 14.4890 | 17.9550 |
| reddit | TGAT | 73.9931 | 72.8515 | 72.3590 | 22.4485 | 14.9865 |
| wikipedia | TGN | 33.9989 | 42.5045 | 32.0670 | 30.8448 | 30.9712 |
| reddit | TGN | 41.1114 | 69.6199 | 56.4857 | 10.7818 | 10.3847 |

Mean beats all four in all cells: **False**.
Independent replay: 200 explanations; max probability error 0.0.

TGN uses the original frozen checkpoint memory; no historical memory rollout. CoDy uses official search plus the disclosed QIEA/cap adapter. Random is best-of-500, not a SOTA method.
GreeDy preserves its original rounded budget; mismatched rows below prevent an exact equal-cap claim. Surrogate evaluations are additional computation, not free model calls.
Ten query-bootstrap intervals are preliminary and not evidence of general SOTA superiority. Development means cannot be treated as independent confirmation.

## tgat_wikipedia
GreeDy cap mismatch rows: [0, 3, 5, 6]

- vs qiea: -8.2987 pp; 95% CI [-24.99289207160473, 0.07994204759597778]; W/T/L 2/7/1.
- vs greedy: -1.0598 pp; 95% CI [-2.4462774919811636, -0.10403573513031006]; W/T/L 1/5/4.
- vs cody: +8.0786 pp; 95% CI [0.8282266557216644, 17.030365578830242]; W/T/L 6/4/0.
- vs random: +4.6126 pp; 95% CI [0.7977631348185241, 10.083460197085511]; W/T/L 10/0/0.

## tgat_reddit
GreeDy cap mismatch rows: [1, 3, 7]

- vs qiea: +1.1416 pp; 95% CI [-0.2983602617823635, 3.707707759418554]; W/T/L 7/1/2.
- vs greedy: +1.6341 pp; 95% CI [0.0028821667365264148, 4.477312294604417]; W/T/L 5/2/3.
- vs cody: +51.5445 pp; 95% CI [28.02012730549177, 74.73010792330024]; W/T/L 10/0/0.
- vs random: +59.0065 pp; 95% CI [37.05059555121625, 79.81724603139446]; W/T/L 10/0/0.

## tgn_wikipedia
GreeDy cap mismatch rows: [0, 2, 4, 9]

- vs qiea: -8.5056 pp; 95% CI [-19.417782425880432, 0.48264347761868415]; W/T/L 3/2/5.
- vs greedy: +1.9319 pp; 95% CI [-14.10917055606842, 22.323626033961773]; W/T/L 3/0/7.
- vs cody: +3.1541 pp; 95% CI [-2.198894675821066, 7.327468626201152]; W/T/L 8/1/1.
- vs random: +3.0277 pp; 95% CI [-0.09199336543679228, 6.193124298006294]; W/T/L 8/0/2.

## tgn_reddit
GreeDy cap mismatch rows: [0, 2, 4, 5, 6, 7]

- vs qiea: -28.5085 pp; 95% CI [-47.64280153717846, -11.869894841685893]; W/T/L 2/0/8.
- vs greedy: -15.3743 pp; 95% CI [-31.59545488539152, -0.054201334714889526]; W/T/L 1/1/8.
- vs cody: +30.3296 pp; 95% CI [18.300233574584126, 41.57042354159057]; W/T/L 10/0/0.
- vs random: +30.7267 pp; 95% CI [18.388117088004947, 42.07992755062877]; W/T/L 10/0/0.


## Development evidence and adaptation

| Cell | Uncorrected | Corrected | QIEA | GreeDy |
|---|---:|---:|---:|---:|
| tgat_wikipedia | 44.1977 | 44.3070 | 39.1358 | 39.3297 |
| tgat_reddit | 79.6638 | 80.6773 | 89.1714 | 80.1434 |
| tgn_wikipedia | 19.5923 | 37.3861 | 40.2200 | 28.4313 |
| tgn_reddit | 40.7528 | 45.8233 | 76.0457 | 67.5254 |

The corrected candidate was frozen after observing development TGN Wikipedia failure and before confirmation explanation results. No per-cell tuning, target replacement, confirmation-driven changes, or new confirmation batches occurred. The original candidate, the portability failures, and their sources are retained.

TGAT time precision was corrected in the new adapter: CSV root times remain float64; recursively sampled neighbor times remain float32. This exactly reproduces the previous Wikipedia TGAT development fidelity (44.197697463678196). TGN preserves native batch-coupled head masking and therefore uses slot responses rather than TGAT context-aligned responses. This is an architecture-specific approximation; strong cross-model cancellation claims are not established.

The selected candidate queries native joint outcomes to correct its mechanism proposals. Its 500-full-query cap includes empty and all singleton calls, but lower-layer calls and up to 60k joint top-layer scores add compute. Native QIEA uses its original 500 iterations; native GreeDy can use more full evaluations. No equal-FLOP or equal-time claim is made.

## Observed confirmation cost

| Cell | Method | Mean seconds | Mean native selection calls | Mean lower batches | Mean top scores |
|---|---|---:|---:|---:|---:|
| tgat_wikipedia | corrected | 8.41 | 413.50 | 80.00 | 11653.70 |
| tgat_wikipedia | qiea | 4.28 | 501.00 | — | — |
| tgat_wikipedia | greedy | 1.75 | 190.20 | — | — |
| tgat_wikipedia | cody | 1.66 | 184.80 | — | — |
| tgat_wikipedia | random | 4.01 | 500.00 | — | — |
| tgat_reddit | corrected | 30.64 | 500.00 | 257.80 | 47045.20 |
| tgat_reddit | qiea | 6.17 | 501.00 | — | — |
| tgat_reddit | greedy | 18.21 | 1859.80 | — | — |
| tgat_reddit | cody | 2.42 | 201.00 | — | — |
| tgat_reddit | random | 4.74 | 500.00 | — | — |
| tgn_wikipedia | corrected | 22.00 | 487.90 | 76.60 | 41991.00 |
| tgn_wikipedia | qiea | 4.22 | 501.00 | — | — |
| tgn_wikipedia | greedy | 4.21 | 529.40 | — | — |
| tgn_wikipedia | cody | 1.64 | 169.90 | — | — |
| tgn_wikipedia | random | 4.08 | 500.00 | — | — |
| tgn_reddit | corrected | 32.57 | 500.00 | 161.60 | 60161.60 |
| tgn_reddit | qiea | 5.73 | 501.00 | — | — |
| tgn_reddit | greedy | 22.25 | 2505.90 | — | — |
| tgn_reddit | cody | 2.28 | 201.00 | — | — |
| tgn_reddit | random | 4.53 | 500.00 | — | — |

Calls exclude common target preparation and final independent replay; baseline counters exclude their initial full prediction. CoDy counts its connector evaluations. Timing includes per-case selection and serialization, not checkpoint loading.

## Evidence boundaries

All three audit bundles together replay 600 method/case explanations (baseline repeats across development audits are counted). Identity smoke covers 40 development cases; 14 additional deterministic joint recompositions pass. Four search-unit tests pass. Frozen native assets are SHA-256 verified. TGN memory remains unchanged.

Random is a control. CoDy is official search with the disclosed QIEA candidate/cap adapter, not its original paper table. No new cross-model matched-compute correction ablation was run; gains over the uncorrected method cannot be attributed exclusively to the interaction mechanism. These are small native CF-existing samples, not a full temporal test benchmark or a stable SOTA claim.

## Posthoc diagnosis (not used for selection)

For each cell, inspect its worst corrected-v1 deficit to QIEA in the confirmation cohort. These four selected examples establish failure modes, not their population frequency. No method or hyperparameter was changed using this diagnosis. Additional diagnostic forwards occur after sealed decisions and are not selection queries.

| Cell | Event | Ours Fid pp | QIEA Fid pp | Surrogate prefers QIEA set | QIEA set visited in initial search |
|---|---:|---:|---:|---|---|
| tgat_wikipedia | 155806 | 7.4341 | 90.7994 | True | False |
| tgat_reddit | 196157 | 96.9973 | 98.1166 | True | False |
| tgn_wikipedia | 96373 | 1.8595 | 46.0647 | False | False |
| tgn_reddit | 509361 | 1.7351 | 91.5998 | False | False |

TGAT examples show missed proposals despite a surrogate preference for the better QIEA set. TGN examples show incorrect surrogate ranking as well as unvisited QIEA sets. Neither search-only enlargement nor better selected-set calibration alone is shown sufficient. See missed_sets_diagnostic.json and confirmation_failure_diagnostics.json.
