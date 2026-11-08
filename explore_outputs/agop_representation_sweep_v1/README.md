# Event-gate AGOP representation sweep

Read REPORT_ZH.md for results. PROTOCOL.md was frozen before native execution.
All outputs are real Wikipedia/TGN replays; no image-generation tools are used.
Source, case, development-winner and per-split selection locks record SHA-256.

Python used: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
From this repository root, run `run.py` in this directory with these arguments
in this exact order (preserve old outputs when making changes):

```
prepare
fit --split dev
evaluate --split dev
report --split dev
fit --split validation
evaluate --split validation
report --split validation
```

Then run `summarize.py` with the same Python interpreter to create the report,
figures and explicitly posthoc descriptive diagnostics. Native weights, data,
full-history caches and sources are read from adjacent old-camel and the source
paths recorded in SOURCE_LOCK.json; restore those to reproduce elsewhere.
No model is trained or modified. No RFM iteration is performed.

Compressed fit NPZ files hold six captured layer arrays indexed by bitmask,
with NaN at histories not yet queried, plus full-history references, decoder
weights and calibration-only scaling. Outcomes NPZ files have every binary
history. Bits map to the sorted real event IDs in CASES.json. The selector
does not read outcomes before sealing its scores and proposals.
