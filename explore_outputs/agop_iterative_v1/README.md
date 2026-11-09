# Iterative AGOP selection and replay

Implemented and run on `main`. AGOP is **target logit with respect to actual
pre-encoder features**, using the original native graph-sum TGN.

[Full pilot report](runs/pilot18/REPORT.md) ·
[Comparison plot](runs/pilot18/comparison.png) ·
[Protocol](PROTOCOL.md) · [Per-case data](runs/pilot18/per_case.csv)

The subsequent [native MemExplainer comparison](../agop_iterative_native_v1/README.md)
uses full native pools and the original memory-only evaluation on 20 different,
consecutive native targets. Its results are separate from this restricted pilot.

On 18 reused queries, keeping three of eight events, four rounds achieved mean
absolute probability error **23.177 pp**, versus **25.728** for the old one-round
AGOP +8, **34.932** for restricted native MemExplainer, **28.992** for its +8
variant, and **27.003** for random8. Iteration reached the exhaustive keep3
optimum on all 18 cases. The frozen-AGOP iterative control reached **23.397**:
refitting improves two cases and ties sixteen. This small incremental gain
does not yet establish that refitting is the main source of improvement.

The loop averages 31.56 selection probes and 50.78 total calibration/search
replays per case, plus 11.67 gradients. Random with the same total replay count
achieves **23.254 pp**. The remaining 0.076 pp gap is small, and replay-count
matching excludes the extra backward cost. These are exploratory reused cases,
one checkpoint and a small candidate pool, not a fresh holdout or efficiency
superiority result.

## What the loop does

1. Fit the feature AGOP at five native history states and select a keep3 subset
   plus seven one-swap alternatives, reproducing the original first round.
2. Replay those proposals and retain the smallest actual probability error
   relative to the original full-history prediction.
3. Around that best history, replay every one-event removal/reinsertion to
   update the additive feature map; refit logit gradients at five local states.
4. Select up to eight new proposals, replay, retain the best, and repeat for
   four rounds. Previously removed events can return. Repeated centers reuse
   their identical fitted geometry; previously probed subsets are not repeated.

The complete feature metric is saved as factors `G` in each round NPZ:
`M = G.T @ G / len(G)`. Its quadratic term and the affine residual terms both
enter subset scoring. The 1720D coordinates are the parent's exact orthonormal
representation of the 11008D pre-encoder input for this graph-sum model.

## Run and verify

From the main repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m unittest discover -s explore_outputs/agop_iterative_v1 -p test_search.py -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/agop_iterative_v1/run.py \
  --output explore_outputs/agop_iterative_v1/runs/NEW_RUN

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/agop_iterative_v1/analyze.py \
  --output explore_outputs/agop_iterative_v1/runs/NEW_RUN
```

Use a new output directory; existing results cannot be overwritten by the runner.
`--limit 1` runs a smoke case. `--parent PATH` points to the existing
`agop_layer_pairs_v1` experiment, defaulting to the local `popular-fish` worktree.
Its audited feature/native adapters refer to the `old-camel` assets and the
original MemExplainer source in this main checkout. These are **read-only local
dependencies**, not imported Git history; a fresh clone must restore them.
Exact files and SHA-256 hashes are in each run's `MANIFEST.json`.
NumPy factor/state caches remain local under the repository's existing ignore
rules; numerical summaries, source and reports are ordinary repository files.

The full run completed in 70 seconds. Four unit tests passed. The saved-result
audit independently checked all 144 method-round records, including proposal
generation, scores, fixed-reference acceptance and frozen-gradient invariance.
Native forward parity, two-step directional finite differences, original
first-round reproduction and independent final-history replay also passed.
