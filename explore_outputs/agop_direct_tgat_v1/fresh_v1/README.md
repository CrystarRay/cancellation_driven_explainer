# New-target check with equal-compute aggregation controls

Read [the fixed new-query result](runs/fresh20/REPORT.md),
[interpretation](FINDINGS.md),
[protocol](PROTOCOL.md), [scientific changes](SCIENTIFIC_CHANGELOG.md) and
[comparison boundaries](COMPARABILITY_REPORT.md).

The narrow question is whether mean squared gradients (diagonal AGOP) adds
event-ranking information beyond mean absolute gradients from exactly the
same 16 direct TGAT gradients. Also retain one original gradient and the
absolute contextual mean gradient as references. No IG/rank/noise tuning.

Use the existing TemGX Python and the same single-thread environment:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.

```bash
python -m unittest discover -s explore_outputs/agop_direct_tgat_v1/fresh_v1 -p test_fresh.py -v
python explore_outputs/agop_direct_tgat_v1/fresh_v1/run_fresh.py prepare --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/fresh_v1/run_fresh.py score --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/fresh_v1/run_fresh.py evaluate --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/fresh_v1/run_fresh.py audit --output NEW_RUN
python explore_outputs/agop_direct_tgat_v1/fresh_v1/analyze_fresh.py --output NEW_RUN
```

Preparation inventories existing target-bearing plans and hashes all inputs,
then fixes 20 structurally eligible queries outside the recovered exclusion
set. The default source assets are the same parent checkpoint/dataset. The
parent's native evaluator and replay audit are imported unchanged.
