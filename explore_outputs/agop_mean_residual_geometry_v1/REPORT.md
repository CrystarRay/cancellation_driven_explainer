# Mean-orthogonal AGOP geometry: native TGN diagnostic

Completed bounded mechanism experiment; all20 prespecified new nodes retained.
This is current-memory sensitivity at one timepoint, not event selection.

## Main held-out evidence

| Method | Held-out capture (%) |
| --- | --- |
| Mean direction (1D) | 73.80 |
| Best AGOP direction (1D) | 73.77 |
| Mean + random (8D) | 74.96 |
| Mean + learned residual (8D) | 95.17 |
| AGOP (8D) | 95.17 |
| Diagonal AGOP (8D) | 19.53 |
| Learned residual (7D) | 21.37 |
| Random complement (7D) | 1.16 |

Equal-rank primary comparison, mean+learned residual versus mean+random:
mean gain **20.21 percentage points**;
20 wins / 0 ties / 0 losses.
Descriptive node-bootstrap interval: [17.41, 23.42] percentage points.
AGOP8 versus the best AGOP1 direction adds **21.40 percentage points** on average.
These comparisons distinguish extra directions from mere sign cancellation
along the mean or a suboptimal choice of a single direction.

## Real native forward interventions

Energy is mean squared logit change divided by squared perturbation magnitude,
averaged over held-out partners, signs and basis directions. All methods receive
equal L2 perturbations; four random-complement spaces are averaged per node.

| Amplitude (%) | Method | Actual energy | Actual / fit prediction | Actual / held-out gradient | Linear NRMSE | RMS logit change (node mean) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.100000 | Learned residual (7D) | 0.004467 | 0.847087 | 0.999727 | 0.009027 | 0.000321 |
| 0.100000 | Random complement (7D) | 0.000245 | 1.055231 | 0.999965 | 0.006159 | 0.000074 |
| 0.100000 | Mean + learned residual (8D) | 0.016785 | 0.947942 | 1.000031 | 0.004646 | 0.000639 |
| 0.100000 | Mean + random (8D) | 0.013091 | 0.984588 | 1.000120 | 0.001992 | 0.000565 |
| 1.000000 | Learned residual (7D) | 0.004466 | 0.846860 | 0.999459 | 0.022295 | 0.003213 |
| 1.000000 | Random complement (7D) | 0.000245 | 1.054880 | 0.999633 | 0.016049 | 0.000745 |
| 1.000000 | Mean + learned residual (8D) | 0.016782 | 0.947775 | 0.999854 | 0.011400 | 0.006388 |
| 1.000000 | Mean + random (8D) | 0.013089 | 0.984439 | 0.999969 | 0.004739 | 0.005648 |

Paired actual-response comparisons:
```json
[
  {
    "mean_difference": 0.004221928735195554,
    "median_difference": 0.0036404051653132633,
    "wins": 20,
    "ties": 0,
    "losses": 0,
    "descriptive_node_bootstrap_95": [
      0.0034058382334804663,
      0.005242984223067181
    ],
    "relative_amplitude": 0.001,
    "left": "residual7",
    "right": "random7",
    "median_per_node_ratio": 19.43769380564349,
    "ratio_of_mean_energies": 18.204697220179913,
    "ratio_defined_nodes": 20
  },
  {
    "mean_difference": 0.0036941876432961098,
    "median_difference": 0.0031853545196491046,
    "wins": 20,
    "ties": 0,
    "losses": 0,
    "descriptive_node_bootstrap_95": [
      0.002980108454295406,
      0.004587611195183783
    ],
    "relative_amplitude": 0.001,
    "left": "mean_residual8",
    "right": "mean_random8",
    "median_per_node_ratio": 1.2629951405133486,
    "ratio_of_mean_energies": 1.2822031684084148,
    "ratio_defined_nodes": 20
  },
  {
    "mean_difference": 0.004220814297561407,
    "median_difference": 0.003628834370037923,
    "wins": 20,
    "ties": 0,
    "losses": 0,
    "descriptive_node_bootstrap_95": [
      0.003402894901663568,
      0.0052405252368515065
    ],
    "relative_amplitude": 0.01,
    "left": "residual7",
    "right": "random7",
    "median_per_node_ratio": 19.417665729283904,
    "ratio_of_mean_energies": 18.205881485396784,
    "ratio_defined_nodes": 20
  },
  {
    "mean_difference": 0.0036932125103662306,
    "median_difference": 0.003175230073783182,
    "wins": 20,
    "ties": 0,
    "losses": 0,
    "descriptive_node_bootstrap_95": [
      0.002977533038955622,
      0.004585459582245068
    ],
    "relative_amplitude": 0.01,
    "left": "mean_residual8",
    "right": "mean_random8",
    "median_per_node_ratio": 1.262195322012952,
    "ratio_of_mean_energies": 1.2821714197961622,
    "ratio_defined_nodes": 20
  }
]
```

Actual/fit-predicted energy includes fit-to-held-out sampling error; actual/test
gradient energy isolates local-linearity error. Higher sensitivity is the
endpoint here, not lower prediction error or better classification accuracy.
Individual cases and absolute response sizes are in response_table.csv.
At0.1% amplitude, residual actual/fit-predicted energy varies across nodes from
0.368 to3.573
(median0.891). Thus sensitive directions
transfer more consistently than the precise magnitude calibration. Average
residual RMS logit change is0.000321; the large
relative ratio against random directions does not imply a large absolute
prediction change at these deliberately small perturbation sizes.

## Setup and qualification

Frozen native one-layer graph-sum TGN, same checkpoint as the latest native
MemExplainer comparison. Full native history replay through140000 in original
batches of100. Twenty new source anchors with at least8 historical partners,
chosen by structure and fixed seed;64 fit plus64 disjoint held-out partners per
anchor. Input: one anchor's current172D memory. Future updates are not replayed
after these perturbations. All neighbours and all other node memories stay fixed.

The seven residual directions are eigenvectors after removing the complete
signed mean-gradient direction. Mean+random has the same8D budget as
mean+residual. Top1 AGOP controls for choosing a better single direction.
All bases were locked before held-out gradient and forward evaluation.

Directional derivative qualification: **180/180** pass
the two-step frozen tolerance. Zero-perturbation checks:20/20 exact.
Scalar/batched fit checks:<1e-10. Ordinary native autograd is unchanged.
Logical perturbed partner queries:271,360.
Fit plus evaluation wall time:244.2s;
evaluation peak RSS:1.23GiB. The original fit-process
peak was not saved after the summary-serialization error; an intermediate
process observation was2.21GiB and is not a peak measurement.

All fit matrices and the memory cache completed before a NumPy-boolean JSON
serialization failure in the audit summary. An explicit bool conversion and
summary-only recovery fixed this engineering issue before any held-out
evaluation. Checksums confirm no fitted values changed. Original source, locks
and failed log are preserved in failed_summary_attempt/; see ENGINEERING_RECOVERY.json.

## Limits and comparability

One checkpoint, one timepoint, one graph. Node bootstrap is descriptive and
does not imply independent training replicates. Eligible active/high-degree
sources are a structural subset, not all nodes. Held-out pairs are new within
each anchor but partners can recur across different anchors. Unobserved links
are not asserted negative labels; no accuracy metric is evaluated.

Residual and full-AGOP directions use fit queries only. The chosen8D budget is
preset, not a learned intrinsic dimension. Synthetic memory perturbations need
not be reachable by actual events. This does not establish event attribution,
causal memory semantics, temporal persistence, compression or selection gains.

The earlier95.14% experiment used another attention TGN, future-update gradients
and a numerical derivative convention. Do not merge those percentages with this
native present-memory experiment. Existing context-averaged native cache
statistics are separately saved in EXISTING_CACHE_DIAGNOSTIC.json; they are
exploratory and use a different averaging distribution.

Source/checkpoint/cases and bases were frozen; final checks verify all locked
parent and source files unchanged. No MemExplainer event-selection table was
modified. No novelty or conference-level superiority claim is made.

## Artifacts

- geometry_summary.png / .pdf: coverage and actual response plots.
- capture_table.csv:160 method/node rows; response_table.csv:320 rows.
- geometry_table.csv:20 node spectra/mean-direction diagnostics.
- fit/, test/, responses/: raw gradients, fitted directions and actual changes.
- PROTOCOL.md, CASES.json, SOURCE_LOCK.json, FIT_LOCK.json, FINAL_AUDIT.json.
