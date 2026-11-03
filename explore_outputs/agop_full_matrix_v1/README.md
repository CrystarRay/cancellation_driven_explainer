# Full AGOP event-set diagnostic

Start with REPORT.md and full_table.csv once execution completes. PROTOCOL.md
was fixed before new selection/removal outcomes. plan.json locks inherited code,
data/checkpoints, scores, evaluations, tests and the new implementation.

The exact commands, from the repository root, use:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=/home/chenruizhang/.conda/envs/TemGX/bin/python
$PYTHON -m unittest discover -s explore_outputs/agop_full_matrix_v1 -p test_selector.py -v
$PYTHON explore_outputs/agop_full_matrix_v1/full_matrix.py prepare
$PYTHON explore_outputs/agop_full_matrix_v1/full_matrix.py selections
$PYTHON explore_outputs/agop_full_matrix_v1/full_matrix.py evaluate --setting wikipedia_tgat
$PYTHON explore_outputs/agop_full_matrix_v1/full_matrix.py audit --setting wikipedia_tgat
```

Repeat evaluate/audit for reddit_tgat, wikipedia_tgn and reddit_tgn, then run:

```bash
$PYTHON explore_outputs/agop_full_matrix_v1/full_matrix.py analyze
$PYTHON explore_outputs/agop_full_matrix_v1/write_report.py
```

Writers refuse to overwrite existing artifacts. These commands document the
completed run; reproduction should use a new isolated copy/output directory and
retain the original bundle. Do not delete the evidence to rerun commands.

No backward passes or training are needed. The new full-matrix selector and
single-gradient joint control use cached gradients only. All selected histories,
including reused baselines, are independently replayed with the native model.
