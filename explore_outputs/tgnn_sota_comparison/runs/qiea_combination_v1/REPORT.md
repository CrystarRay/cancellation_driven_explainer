# Mechanism-guided combination search v1

Candidate-only, deletion-only, no retraining or true-forward search correction.
Fidelity is signed probability change in percentage points. Higher is better.

| Method | Development10 | Disjoint validation10 |
|---|---:|---:|
| mechanism_greedy | 35.481 | 33.635 |
| additive_combination | 24.192 | 27.799 |
| mechanism_combination | 44.198 | 35.200 |
| qiea | 39.136 | 33.788 |
| greedy | 39.330 | 35.063 |

## Validation paired differences (new mechanism search minus comparator)

- mechanism_greedy: +1.565pp, query-bootstrap95% [0.0, 3.9327190816402435], W/T/L=2/8/0.
- additive_combination: +7.401pp, query-bootstrap95% [1.651717722415924, 14.432145390659564], W/T/L=6/4/0.
- qiea: +1.411pp, query-bootstrap95% [-1.645715890917927, 5.70015242137013], W/T/L=3/5/2.
- greedy: +0.137pp, query-bootstrap95% [-1.0764422454521991, 1.2668345333077013], W/T/L=2/6/2.

Candidate gates: {'search_gain_mean_positive': True, 'mechanism_gain_mean_positive': True, 'both_bootstrap_lower_bounds_positive': False}

Independent native replay: 100 explanations PASS; source/checkpoint/plan hashes PASS.
Both primary controls use identical native singleton information, model, deletion cap and evaluator.
Combination search uses more surrogate evaluations; it does not get additional native joint outcomes during selection.
A better surrogate score is not a guarantee of better true fidelity; per-target counterexamples are retained in analysis.json.
Development targets were previously inspected; validation is disjoint within this experiment, not certified temporal test data.
No hyperparameter sweep or post-result method selection was performed. This ten-target validation cannot establish SOTA.
Native GreeDy uses round while QIEA/Ours use floor; any cap mismatches below prevent a strict equal-budget headline.
[{'method': 'greedy', 'row_index': 3, 'matched_cap': False}, {'method': 'greedy', 'row_index': 7, 'matched_cap': False}]

See lock.json, source archive, PROTOCOL.md, full selection/landscape files, and analysis.json.
