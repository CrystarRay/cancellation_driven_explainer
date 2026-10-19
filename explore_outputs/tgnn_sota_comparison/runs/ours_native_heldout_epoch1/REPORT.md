# Ours native execution

Checkpoint stage: **provisional**. One explainer seed,
10 fixed targets, 0 failures.

| Dataset | Model | Ours native fidelity+ (mean) |
|---|---|---|
| Wikipedia | TGAT | 4.112323 |

Metric: absolute deletion logit change. Native budget fraction:
0.172012832936, grid index20. Candidate count:
60–324; all native
computational events are eligible. This is not a probability score or the
requested five-seed SOTA comparison table.

Maximum singleton identity error: 9.54e-07.
Independent replay: 520 native budget evaluations,
maximum saved/replayed discrepancy 3.63e-07.

See ledger.jsonl, explanations/, per-target .audit.json files and
posthoc_native_audit.json for raw evidence. Target selection is prospectively
restricted to the actual trainer's temporal test set; the original native
selector's split mismatch is documented separately. No published baseline has
been evaluated here, so this result does not establish superiority.
