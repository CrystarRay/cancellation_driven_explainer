# Reproduction commands

Run from the repository root. `--asset-root` is read-only; assets must match
the SHA256 values in the existing full-panel100 artifact. The default configs
also work without this override if assets are materialized under this worktree.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.why_query_paths \
  --config configs/wikipedia_batch.yaml \
  --input explore_outputs/tgnn_mechanism_discovery/results/wikipedia_full_panel100.json \
  --asset-root /home/chenruizhang/projects/new_direction_for_tgnn/assets \
  --count 20 \
  --output explore_outputs/tgnn_mechanism_discovery/results/why_query_paths_wikipedia20.json

PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.why_query_paths \
  --config configs/reddit_batch.yaml \
  --input explore_outputs/tgnn_mechanism_discovery/results/reddit_full_panel100.json \
  --asset-root /home/chenruizhang/projects/new_direction_for_tgnn/assets \
  --count 20 \
  --output explore_outputs/tgnn_mechanism_discovery/results/why_query_paths_reddit20.json

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python tests/run_tests.py

/home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/tgnn_mechanism_discovery/runs/why_query_paths20/audit.py
```

The smoke invocation uses the Wikipedia command with `--count 1` and output
`results/why_query_paths_wikipedia_smoke1.json`; its case payload is compared
exactly against the full run's first case. Full runs use one Torch thread and
execute independently. Source/config/protocol snapshots and SHA256 values are
retained beside this file. Runtime/environment/asset hashes and the actual
invocation are also embedded in each result JSON.

## Explicitly post-first-round affine factorial

The separate protocol is `PREREG_WHY_AFFINE_FACTORIAL.md`. These commands keep
the original result files intact and use exactly the same 40 cases:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.why_affine_factorial --dataset wikipedia \
  --asset-root /home/chenruizhang/projects/new_direction_for_tgnn/assets

PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.why_affine_factorial --dataset reddit \
  --asset-root /home/chenruizhang/projects/new_direction_for_tgnn/assets

/home/chenruizhang/.conda/envs/TemGX/bin/python \
  explore_outputs/tgnn_mechanism_discovery/runs/why_query_paths20/audit_affine.py
```

New follow-up source/protocol snapshots are stored separately under
`followup_source_archive/` and `followup_source_manifest.json`; the original
source snapshots and first-round outputs remain intact.
