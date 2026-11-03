# Reproduction and execution

Interpreter: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
Use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.
CPU only, frozen model, no optimizer/training. Run in a fresh directory with unchanged assets.

Stages:

```bash
python bridge.py prepare
python -m unittest discover -s . -p 'test_*.py' -v
python run.py qualify
python run.py fit
python run.py evaluate
python analyze.py
```

`fit` completes and hashes every selection before `evaluate` is launched.
The prior event/state caches are read-only. The initial smoke output failed
JSON serialization; the first fit later stopped on weak-mode orthogonality.
Both attempts remain in their named directories. See SCIENTIFIC_CHANGELOG.md
and SOURCE_AMENDMENT.json for the scalar conversion and span-preserving QR fix.
No selection metric, candidate panel, budget or target changed.

Source paths and hashes are in SOURCE_LOCK.json and DEPENDENCIES_LOCK.json.
The checkpoint hash and prior memory cache identity are in PROTOCOL.json.
The experiment uses no observations after its locked query boundary.

Additional stages: `audit_fit.py`, `numerical_followup.py`, `figures.py`, `write_conclusions.py`, then `finalize.py`. The numerical follow-up is post-hoc and does not change the primary comparison. The final figure shows the stronger shared-probe mean-gradient comparator.
