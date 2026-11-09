# Iterative AGOP versus MemExplainer in its native evaluation

This experiment runs on `main`. It moves both methods into the original
MemExplainer link-explanation task: full native attribution candidate pools,
selected-event memory replay, and unchanged original neighbor lookup.
The earlier eight-event restricted-pool results are a separate experiment.

[Short report](SHORT_REPORT.md) · [Primary KL results](runs/native20_kl/REPORT.md) · [KL protocol](PROTOCOL_KL.md) ·
[Native evaluator adapter](native_protocol.py) · [AGOP loop](native_search.py)

Primary metric is **native KL(original || selected)**, lower is better. The same
native KL now controls replay acceptance and random best-of-budget selection;
AGOP remains logit wrt pre-encoder features. On 20 targets, mean KL is:

| Method | Mean native KL |
| --- | ---: |
| Native MemExplainer | 0.064789 |
| One-round AGOP +8 | 0.020834 |
| Iterative AGOP | 0.008300 |
| Frozen-AGOP iteration | 0.004002 |
| Random8, KL-best | 0.025099 |
| Random, matched total replay budget | 0.006356 |

Iterative AGOP improves over native MemExplainer on all 20 targets. Mean KL gain
is 0.056489, with source-cluster bootstrap interval [0.019228, 0.101918]. It also
improves over one round and random8 in this pilot. A benefit from **refitting**
itself or a computational-efficiency advantage remains unestablished: frozen
iteration and total-budget-matched random have better mean KL.

[The previous probability-acceptance run](runs/native20/REPORT.md) is preserved.
Re-running with native KL acceptance happened to retain the same final AGOP
subsets on these targets; random baselines changed because selection now uses KL.
The new run reuses actual prior replay features by history identity and physically
replays gradient contexts and new histories. All required histories count toward
logical budgets even when cached; its 55.5-second warm-cache runtime is not a
speedup claim. Native evaluation checks, 160 round audits and 1278 independent
dense probe checks passed.

Twenty consecutive targets follow the native configuration's 100 warm-up
batches. Attribution traces from batch zero at depth five with no child
pruning. Both methods keep three events; AGOP is logit wrt pre-encoder features
and refits around the incumbent replayed history for up to four rounds.
The native candidate support is shared; AGOP does not use LRP contribution
values. A frozen-gradient iterative control and random8 are included.

The native attribution body is unchanged, and its **literal selected-history
evaluation body** checks every final method selection. The original MOSEK
optimizer is unavailable, so exhaustive enumeration solves exactly the same
cardinality-constrained signed-logit KL objective. This substitution and the
20-target/keep3 pilot size are disclosed; this is not an untouched full-script
or paper-level reproduction. The checkpoint is the existing native-trained
checkpoint, without retraining. Native targets here are from the training
prefix used by the original explanation script, not the model test split.

## Run the KL comparison

Requires the preserved `runs/native20` preparation and replay caches. Use a new
output directory. To recreate those inputs first, run `run_native.py prepare`
and `run_native.py compare` with a fresh `--output` directory, then supply it to
`run_native_kl.py prepare --previous PATH`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m unittest discover -s explore_outputs/agop_iterative_native_v1 -p 'test_native*.py' -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/agop_iterative_native_v1/run_native_kl.py prepare \
  --output explore_outputs/agop_iterative_native_v1/runs/NEW_KL_RUN

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/agop_iterative_native_v1/run_native_kl.py compare \
  --output explore_outputs/agop_iterative_native_v1/runs/NEW_KL_RUN

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/agop_iterative_native_v1/analyze_native_kl.py \
  --output explore_outputs/agop_iterative_native_v1/runs/NEW_KL_RUN
```

The runner reuses the existing read-only feature/native adapters and checkpoint
in the `popular-fish`/`old-camel` worktrees, like the first iterative experiment.
The original MemExplainer source is in this checkout under
`explore_outputs/tgnn_sota_comparison/sources/MemExplainer`.
Each run's manifest records exact source/data/checkpoint paths and hashes.
A fresh clone requires those local dependencies to be restored. NPZ feature,
gradient and random-panel caches remain local under existing ignore rules.

The large-pool selector enumerates all keep3 scores without allocating a
subset-by-feature matrix. Tests verify equivalence to the original dense
feature-space AGOP score and support for pools exceeding 64 events. Each run
also verifies native warm-up, derivatives, exact native objective optimization,
literal native evaluation, sealed selections and independent dense rescoring.
The original probability-acceptance run took 54.5 seconds for preparation and
579.5 seconds for comparison, random controls and native evaluation checks. Random-panel estimates retain Monte Carlo uncertainty.
