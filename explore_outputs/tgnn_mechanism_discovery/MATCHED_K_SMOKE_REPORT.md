# Matched-target K=5/10/20 robustness smoke

## Status

The preregistered one-case real-checkpoint smoke passed. This is an execution
and validity result, not a prevalence estimate.

## Frozen selection

- 23,622 test targets and 47,244 `(target, root_side)` tuples screened.
- 3,358 tuples were structurally admissible at all K in {5, 10, 20}.
- 508 distinct context nodes remained after context-diverse deduplication.
- The first 100 were frozen by a K-independent, outcome-independent SHA256.
- Manifest SHA256:
  `f46ee4160b5261e0f4a8b7c175b4b1828192fed24a704afd69d52c7d2cbfd96b`.

## Smoke result

Frozen target 156109, source root, shared union panel size 49:

| K | K-specific panel | dependency excess | case gate | crossing logit change |
|---:|---:|---:|:---:|---:|
| 5 | 20 | 0.265548 | pass | 0.565784 |
| 10 | 20 | 0.237181 | pass | 0.269728 |
| 20 | 20 | 0.277600 | pass | 0.061369 |

All three no-op overlay gates had zero logit error and exact trace equality.
All twelve natural-condition/profile baselines had zero absolute error.

The single case shows a useful possibility: prediction sensitivity decreased
strongly with K while deletion-profile recomposition remained above the frozen
0.1 case threshold. The full 100 matched cases are required before calling
this a K-robust population pattern.

## Commands

Freeze selection:

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python3.10 \
  -m sampling_cliff.matched_k_cli \
  --config configs/wikipedia_matched_k.yaml \
  --freeze-selection \
  --output explore_outputs/tgnn_mechanism_discovery/wikipedia_matched_k_selection.json
```

One-case smoke:

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python3.10 \
  -m sampling_cliff.matched_k_cli \
  --config configs/wikipedia_matched_k.yaml \
  --manifest explore_outputs/tgnn_mechanism_discovery/wikipedia_matched_k_selection.json \
  --case-limit 1 \
  --output explore_outputs/tgnn_mechanism_discovery/results/wikipedia_matched_k_smoke1.json
```

Full frozen 100-case run:

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python3.10 \
  -m sampling_cliff.matched_k_cli \
  --config configs/wikipedia_matched_k.yaml \
  --manifest explore_outputs/tgnn_mechanism_discovery/wikipedia_matched_k_selection.json \
  --output explore_outputs/tgnn_mechanism_discovery/results/wikipedia_matched_k100.json
```
