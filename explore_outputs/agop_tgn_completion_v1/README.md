# TGN completion and full comparison table

[REPORT.md](REPORT.md) contains all9 methods × Wikipedia/Reddit × TGAT/TGN,
paired intervals, joint deletion curves and explicit numerical limitations.
Download [full_table.csv](full_table.csv) or [joint_deletion.csv](joint_deletion.csv).

TGN predictions are native and unchanged; gradients through entirely masked
attention rows use a disclosed finite-precision correction. Both final TGN
cohorts passed qualification and independent replay. Original failed runs and
initial correction results remain separate. No trained weights were changed.

Final sources: `correction_v2.py`, `run_v2.py`, inherited `run_tgn.py`, and the
original locked `agop_validation_v1/campaign.py` scoring/evaluation/audit logic.
`full_table.py` audits all four source bundles before export. Each plan lists
exact target IDs, source/data/checkpoint hashes and the gradient convention.

Recorded environment: `/home/chenruizhang/.conda/envs/TemGX/bin/python`, torch2.5.1
CPU. Set OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 and
PYTHONDONTWRITEBYTECODE=1. Existing result directories must not be overwritten.

In a fresh isolated copy with the recorded assets/parent plans, the chronological
commands are `run_tgn.py prepare`, `run_tgn.py run --dataset wikipedia`,
`run_tgn.py run --dataset reddit`, then `run_v2.py prepare`,
`run_v2.py run --dataset wikipedia`, `run_v2.py run --dataset reddit`.
Use the retained MASK_BIN_DIAGNOSIS.json as the documented v2 design evidence.
Run `full_table.py` and `write_report.py` only after all final audits finish.
These two analysis commands may safely regenerate their derived summaries.

The table is a bounded comparison of these implemented rules, not a complete
SOTA reproduction or an attribution of chronological TGN memory formation.
