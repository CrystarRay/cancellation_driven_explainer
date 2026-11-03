# AGOP event selection v1

The researcher's follow-up proposal, selecting events by differences between
two aligned AGOP matrices, is tested separately in
[difference_v1](difference_v1/README.md). Its development result preserves the
original pilot and makes no fresh-target validation claim.

Candidate-only, frozen Wikipedia/TGAT, exact stochastic-history gate gradients,
20 queries × 8-event panels. Start with the
[result and limitations](runs/pilot20/REPORT_ZH.md),
[pre-measurement protocol](PROTOCOL.md),
[scientific changes](SCIENTIFIC_CHANGELOG.md) and
[comparison boundaries](COMPARABILITY_REPORT.md).

Run from the repository root in the existing TemGX environment. Set
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.
The four release assets are read from a local checkout without modifying it.
Choose a new output directory to preserve historical runs.

```bash
python -m unittest discover -s explore_outputs/agop_event_selection_v1 -p test_math.py -v
python explore_outputs/agop_event_selection_v1/experiment.py prepare --output NEW_RUN --asset-root ASSET_CHECKOUT
python explore_outputs/agop_event_selection_v1/experiment.py run --output NEW_RUN
python explore_outputs/agop_event_selection_v1/experiment.py audit --output NEW_RUN
python explore_outputs/agop_event_selection_v1/analyze.py --output NEW_RUN
```

`ASSET_CHECKOUT` must contain `assets/wikipedia/{events.csv,node_features.npy,edge_features.npy,tgat_wikipedia_best.pth}`,
matching `LOCAL_ARTIFACTS.json`. The recorded run used
`/home/chenruizhang/.conda/envs/TemGX/bin/python` and asset checkout
`/home/chenruizhang/projects/new_direction_for_tgnn`.
Preparation and execution refuse existing plan/table destinations.
Run logs, plan hashes, asset hashes, raw logits, context gradients, AGOP matrices,
per-query results, replay audit and aggregate analysis are retained in `runs/pilot20`.
`raw_tables.json` and `logs.json` preserve small, git-visible copies of raw arrays
and execution logs because the repository ignores `.npz` and `.log` files.
The separately loaded-model replay is an implementation audit performed by the
same agent; it is not independent scientific validation.
