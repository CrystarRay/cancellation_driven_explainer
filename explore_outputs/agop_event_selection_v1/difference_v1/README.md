# Selection by differences between aligned AGOP matrices

The follow-up [cached diagnostic](diagnostic_v1/README.md) checks whether event
matrix changes track actual removal effects and inspects the greedy objective.

Read [the result](runs/development20/REPORT.md), [locked protocol](PROTOCOL.md),
[scientific changes](SCIENTIFIC_CHANGELOG.md), and
[comparison boundaries](COMPARABILITY_REPORT.md).

From the repository root, use the existing TemGX Python with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.

```bash
python -m unittest discover -s explore_outputs/agop_event_selection_v1/difference_v1 -p test_difference.py -v
python explore_outputs/agop_event_selection_v1/difference_v1/compare.py prepare --output NEW_RUN
python explore_outputs/agop_event_selection_v1/difference_v1/compare.py run --output NEW_RUN
python explore_outputs/agop_event_selection_v1/difference_v1/compare.py audit --output NEW_RUN
python explore_outputs/agop_event_selection_v1/difference_v1/analyze.py --output NEW_RUN
```

The default source is `../runs/pilot20`, whose git-visible JSON archive supplies
all native logits and contexts. Native audit uses the same locally available
assets recorded by the parent plan. `prepare` requires a new output directory.
Saved results include all estimated matrices and greedy proposal scores.
