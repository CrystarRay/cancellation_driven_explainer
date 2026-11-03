# AGOP response explanation

The research target has moved from counterfactual event selection to describing
how a fixed query responds to historical event availability. Start with the
[response profiles and illustrated query](runs/cached20/REPORT.md),
[protocol](PROTOCOL.md), [scientific changes](SCIENTIFIC_CHANGELOG.md), and
[comparison boundaries](COMPARABILITY_REPORT.md).

Each profile contains signed mean responses, an AGOP sensitivity subspace, and
the centered gradient covariance describing context variation. These are
availability-gate response descriptions, not event-content concepts, causal
mechanisms, or additive explanations of the actual prediction value.

Reuse the existing TemGX Python and parent JSON cache. From the repository root,
set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`:

```bash
python -m unittest discover -s explore_outputs/agop_response_explanation_v1 -p test_profile.py -v
python explore_outputs/agop_response_explanation_v1/explain.py prepare --output NEW_RUN
python explore_outputs/agop_response_explanation_v1/explain.py run --output NEW_RUN
```

No new model evaluation or gradients are needed. Event metadata is read from the
verified local dataset asset recorded by the parent plan. All 20 profiles are
saved in JSON with one preselected illustrated query, summary, and standalone
PNG/PDF. Existing counterfactual/selection experiments remain historical.
