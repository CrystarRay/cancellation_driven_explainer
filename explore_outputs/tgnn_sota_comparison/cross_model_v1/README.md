# Native cross-model counterfactual pilot

Completed, audited; four-cell all-baseline-win target **not met**.
Two datasets (Wikipedia/Reddit), two native backbones (TGAT/TGN), pretrained checkpoints.
See [report](../runs/qiea_cross_model_v1/REPORT.md) and [protocol](PROTOCOL.md).
Four competitors: native QIEA, GreeDy, Random control; official CoDy with QIEA/cap adapter.
`engine.py` contains the isolated architecture adapter. `selection.py` retains the old
combination search; `refinement.py` implements the predeclared native correction.
Frozen attempts, source locks, plans, results and failures are retained.
Audit with `audit_fixed.py`; original audit.py is preserved with its import failure.
[Budget-allocation extension](../cross_model_v2/README.md) reports a second frozen candidate.
No training or background jobs remain.
