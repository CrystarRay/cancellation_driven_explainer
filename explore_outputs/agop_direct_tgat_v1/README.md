# Direct native-TGAT AGOP event scores

The follow-up [fresh-query matched-compute check](fresh_v1/README.md) tests the
development-selected diagonal candidate against mean absolute gradients on
20 new fixed queries. It preserves the original development result below.

This implements the researcher's accepted event-importance comparison:
native autograd message gates, AGOP diagonal and rank-2 activity scores,
ordinary/mean gradients, gate-path Integrated Gradients, summed attention,
recency and random. Start with the
[comparison report](runs/development20_fdchecked/REPORT.md),
[interpretation](FINDINGS.md),
[locked protocol](PROTOCOL.md), [scientific changes](SCIENTIFIC_CHANGELOG.md)
and [comparison boundaries](COMPARABILITY_REPORT.md).

All unique events in the sampled TGAT computation history are candidates.
No eight-event restriction or old multilinear-extension score is used.
Attribution is unsigned salience, and common native structural edits evaluate
it. No method optimizes a prediction-flipping counterfactual.

Use the existing TemGX environment with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`:

```bash
python -m unittest discover -s explore_outputs/agop_direct_tgat_v1 -p test_gates.py -v
python explore_outputs/agop_direct_tgat_v1/run.py prepare --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/run.py score --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/run.py evaluate --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/run.py audit --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/analyze.py --output NEW_RUN
```

Default local asset paths come from the hash-verified original pilot manifest.
Preparation locks scripts, native module/graph code, inputs and all candidates.
Scoring is separate from measuring native removal outcomes. Every native
evaluation history is replayed with a separately loaded model before reporting.

The first run stopped at a finite-difference check before method evaluation;
`runs/development20` retains its plan, 18 completed scoring records, failed
check, and original protocol/script. `FD_INVESTIGATION.json` records the smaller-
step convergence investigation. The new run retains all 20 targets and the
same candidate methods, with the numerical-only check refinement disclosed.
`SMOKE.json` records the original one-query identity/mapping check.

TempME, TGNNExplainer and temporal Shapley are not integrated or run here.
This is a development pilot against the implemented attribution baselines.
