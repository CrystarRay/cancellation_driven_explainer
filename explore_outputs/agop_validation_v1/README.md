# Native AGOP validation campaign

Read [REPORT.md](REPORT.md) for results, failed settings and comparison limits.
The four-setting check is complete: both TGAT settings evaluated and replayed;
both native TGN settings failed numerical qualification. Wikipedia TGAT needed
a disclosed additional finite-difference resolution protocol. All failed
records remain. This is not a complete SOTA comparison.

Existing results must not be overwritten. To independently reproduce in another
isolated copy with the same local assets:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/chenruizhang/.conda/envs/TemGX/bin/python
# prepare requires a fresh runs/ directory and locks the current input hashes
$PY explore_outputs/agop_validation_v1/campaign.py prepare
$PY explore_outputs/agop_validation_v1/campaign.py run --setting wikipedia_tgat
$PY explore_outputs/agop_validation_v1/campaign.py run --setting reddit_tgat
$PY explore_outputs/agop_validation_v1/campaign.py run --setting wikipedia_tgn
$PY explore_outputs/agop_validation_v1/campaign.py run --setting reddit_tgn
# preserve failed runs; extension also requires fresh destination directories
$PY explore_outputs/agop_validation_v1/resolve_numerics.py --setting wikipedia_tgat
$PY explore_outputs/agop_validation_v1/resolve_numerics.py --setting wikipedia_tgn
$PY explore_outputs/agop_validation_v1/resolve_numerics.py --setting reddit_tgn
$PY explore_outputs/agop_validation_v1/analyze.py
$PY explore_outputs/agop_validation_v1/diagnose_tgn.py
$PY explore_outputs/agop_validation_v1/audit_connectors.py
$PY explore_outputs/agop_validation_v1/write_report.py
```

Plans retain exact query lists, independent occurrence counts, environment,
asset paths and SHA256 hashes. Target selection also retains its pre-outcome
inventory, exclusion IDs and shuffled stream. A fresh environment's current
inventory may differ: existing plans are canonical for this recorded campaign.
Analysis is read-only with respect to model/scores/outcomes and may be rerun.
Scores, evaluation and replay hashes link every stage to its locked inputs.
