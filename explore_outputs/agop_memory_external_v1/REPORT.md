# External explanation comparison on the frozen memory-event pilot

All three requested external method families were executed on the same frozen Wikipedia/TGN query task, using disclosed host/protocol adaptations. These are **adapted pilot baselines, not official paper reproductions**.

Twenty queries; eight candidate historical events per query; retain 2/4/6 (4 primary). All other history and the initial memory prefix remain fixed. Removed events are absent from memory replay and neighbor lookup. Lower probability difference and Bernoulli KL(original || selected) are better.

## Primary: retain 4 of 8

| Method | Mean probability difference ↓ | Mean KL ↓ |
|---|---:|---:|
| AGOP rank8 | 0.001478491 | 3.43927702e-05 |
| Full AGOP | 0.001478491 | 3.43927702e-05 |
| Mean-gradient joint | 0.001743509 | 4.24048263e-05 |
| MemExplainer adapted | 0.022121004 | 0.005066332 |
| TempME adapted (128 training pairs) | 0.020592221 | 0.00378960501 |
| TGNNExplainer adapted (original reward) | 0.056541426 | 0.0121158772 |
| TGNNExplainer adapted (KL reward) | 0.003596347 | 0.000119001342 |
| AGOP rank1 | 0.003715144 | 0.000290902987 |
| Memory diagonal | 0.002840350 | 0.000156836407 |
| Single-gradient joint | 0.011714746 | 0.00364310857 |
| Mean absolute event response | 0.003938047 | 0.000354545061 |
| RMS event response | 0.003938047 | 0.000354545061 |
| Read-context only | 0.032631400 | 0.00776919374 |
| Native singleton top-k | 0.002159916 | 7.37565615e-05 |
| Recency | 0.078313904 | 0.0319056127 |
| Random (exact mean) | 0.077420709 | 0.0325429944 |
| Exhaustive oracle (KL) | 0.000680435 | 6.18469428e-06 |

## All budgets: mean probability difference

| Method | Keep 2 | Keep 4 | Keep 6 |
|---|---:|---:|---:|
| AGOP rank8 | 0.032341015 | 0.001478491 | 0.000020682 |
| Full AGOP | 0.032341015 | 0.001478491 | 0.000020682 |
| Mean-gradient joint | 0.035896542 | 0.001743509 | 0.000020682 |
| MemExplainer adapted | 0.040762730 | 0.022121004 | 0.009010289 |
| TempME adapted (128 training pairs) | 0.086253955 | 0.020592221 | 0.029919499 |
| TGNNExplainer adapted (original reward) | 0.048196960 | 0.056541426 | 0.047106185 |
| TGNNExplainer adapted (KL reward) | 0.007966321 | 0.003596347 | 0.000013534 |
| AGOP rank1 | 0.035436963 | 0.003715144 | 0.000027530 |
| Memory diagonal | 0.040488398 | 0.002840350 | 0.000020682 |
| Single-gradient joint | 0.048209860 | 0.011714746 | 0.000020682 |
| Mean absolute event response | 0.043244249 | 0.003938047 | 0.000020682 |
| RMS event response | 0.053513012 | 0.003938047 | 0.000020682 |
| Read-context only | 0.053612395 | 0.032631400 | 0.042182293 |
| Native singleton top-k | 0.038976512 | 0.002159916 | 0.000106451 |
| Recency | 0.079296865 | 0.078313904 | 0.038991151 |
| Random (exact mean) | 0.089606450 | 0.077420709 | 0.050490733 |
| Exhaustive oracle (KL) | 0.006697443 | 0.000680435 | 0.000013534 |

## Paired primary comparisons

Wins/ties/losses below are for AGOP rank8, using per-query probability difference and tolerance1e-12. Mean differences alone can be driven by a few cases.

| Comparator | AGOP wins | Ties | AGOP losses | Mean AGOP minus comparator |
|---|---:|---:|---:|---:|
| MemExplainer adapted | 7 | 13 | 0 | -0.020642513 |
| TempME adapted (128 training pairs) | 6 | 13 | 1 | -0.019113729 |
| TGNNExplainer adapted (original reward) | 19 | 1 | 0 | -0.055062935 |
| TGNNExplainer adapted (KL reward) | 7 | 9 | 4 | -0.002117855 |

## What was actually run

- **MemExplainer adapted:** official GRU LRP, attention/merge LRP, memory backtracking, depth5/no pruning, official normalization, and conditional KL subset optimization. The native MemExplainer architecture failed the initial same-weight forward check. The adapter uses this host’s raw-memory source residual, recursive edge-time cutoff, padding placement and finite-mask/head convention. It uses float64 attribution ratios and unmasked q/k dot-product normalization while preserving native masked attention probabilities. Batch-index backtracking follows actual pre-batch memories. Nonpanel/prefix residual is fixed. These substantive adaptation details preclude calling the result an official reproduction. See MEM_HOST_PROTOCOL.md.
- **TempME adapted:** official motif neural network, three-event motif sampler, concrete masks, BCE predicted-class loss and empirical-prior KL. No compatible trained explainer was found locally. Trained 30 epochs on128 past-only pairs, validated on32 disjoint past-only pairs, all before the evaluation window. This is substantially smaller than full-data training. Native attention weights are gated after softmax, with max event scores across endpoint motifs. Selection uses the same eight candidate IDs; events absent from sampled motifs receive zero, ties use event ID. See TEMPME_PROTOCOL.md.
- **TGNNExplainer adapted, original reward:** official MCTS and released Wikipedia/TGN MLP navigator,100 rollouts,c_puct10. Candidate sets/cardinality and history replay follow this pilot. Synthetic target queries have no observed target-edge feature, so the navigator uses the zero padding feature. Original signed-logit reward can favor a changed, more confident prediction; this differs from absolute probability/KL preservation.
- **TGNNExplainer adapted, KL reward:** identical search with reward=-KL, added before viewing external evaluation outcomes as an objective-alignment control. It is an adapted diagnostic, not the original method objective.

## Verification and cost

- MemExplainer adapter: exact final memory and last-update state; all20 full-query logits match within 8.34e-07. Maximum topology/decoder attribution conservation error before memory backtracking is 3.38e-14. The untraced initial memory remains a fixed residual; the sum over window-event attributions alone need not equal the complete logit.
- Four synthetic attention cases (unmasked, partially masked, fully masked, mixed) verify forward parity and contribution-column conservation. TempME adapter passes three all-one exact-forward checks and three directional finite differences.
- All240 external method/query/budget selections locked before reading exhaustive subset outcomes. Independently reran 181 distinct selected histories with the audited memory-update shortcut and native query forward; 4 primary selections for the first fixed query additionally used full native embedding/update replay. All logits exactly matched the prior cache. Also checked all 7384 MCTS queried-history logits against that independent cache. The parent experiment already checked60 full native histories. An initially redundant full replay of every new selection was stopped after two completed queries (19 histories); its log is preserved.
- MemExplainer adaptation run: 73.77s including shared window attribution setup. TempME training/validation: 85.29s; selected epoch11 by validation loss. These are single CPU runs, not a controlled runtime benchmark.
- TGNNExplainer original-reward search: 200.27s, 3692 queried subsets. KL search: 205.44s, 3692 queried subsets. Both methods genuinely replayed these histories; the exhaustive outcomes were not supplied during search.
- TempME motif coverage: mean3.45/8 candidates (range0–4). This is a material restriction in this panel, whose design includes events outside the direct query neighbor trace.

## Interpretation limits

The comparison establishes performance of these particular adapted implementations in the existing small conditional panel. It does not establish paper-level superiority over MemExplainer, TempME or TGNNExplainer. The panel was originally designed for the AGOP pilot, noncandidate history remains available, there are only five anchors, and the underlying cases were previously inspected. There is one explainer-training/search seed; query rows are not independent population samples. Methods have unequal inference query budgets and training resources.

The original AGOP experiment retained its two finite-difference problem queries (56/60 predefined checks passed); all20 remain in this comparison. No case is removed using external method results. Full AGOP and rank8 remain identical on the primary budget; gains over signed mean-gradient joint still come from only two queries.

## Artifacts

- external_table.csv:240 new method/query/budget rows.
- full_table.csv:1020 rows, including every prior baseline and oracle.
- aggregate_table.csv and paired_contrasts.csv: all methods and budgets.
- comparison.png / comparison.pdf: probability/KL curves.
- SELECTION_LOCK.json, SOURCE_LOCK.json, EXTERNAL_SOURCES.json, EVALUATION_AUDIT.json and MANIFEST.json: selections, source provenance, replay checks and artifact hashes.
- Failed import/parity/conservation attempts and logs remain available; they are not included in numerical method comparisons.
