# Diagnostic: AGOP change and actual event-removal effects

Read [results and controlled examples](runs/cached20/REPORT.md),
[interpretation](FINDINGS.md),
[locked analysis protocol](PROTOCOL.md),
[scientific changes](SCIENTIFIC_CHANGELOG.md), and
[comparison limits](COMPARABILITY_REPORT.md).

Reuses the existing 20-query native-output cache and recorded greedy traces.
No new selector, model training, target collection or native predictions.
The same gate-coordinate AGOP definition is preserved.

Use the TemGX Python from the repository root, with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`:

```bash
python -m unittest discover -s explore_outputs/agop_event_selection_v1/difference_v1/diagnostic_v1 -p test_diagnostic.py -v
python explore_outputs/agop_event_selection_v1/difference_v1/diagnostic_v1/diagnose.py prepare --output NEW_RUN
python explore_outputs/agop_event_selection_v1/difference_v1/diagnostic_v1/diagnose.py run --output NEW_RUN
```

`prepare` creates a new destination and locks source/protocol hashes. The default
source is the existing difference-selector development run. Outputs include
event/state/query ledgers, all greedy-step metrics, controlled examples, a JSON
summary and standalone PNG/PDF. Correlation uncertainty is clustered by query.
