# QIEA native deletion pilot: ten targets

Migration succeeded; Ours has not beaten native QIEA-TGX or GreeDy on this pilot.

Wikipedia / released native TGAT / factual=0 / existed=1 / sparse_ratio=0.1.
Fidelity = 100*(p_full-p_deleted), in percentage points; larger is better. No clipping.

| Method | Fidelity (pp) ↑ |
|---|---:|
| QIEA-TGX (native CF) | 39.14 |
| GreeDy (native) | 39.33 |
| Random search (native, 500 draws) | 23.51 |
| CoDy (official search + QIEA/cap adapter) | 29.14 |
| Ours (QIEA-native port) | 35.48 |
| TGNNSHAP(Event) | Not run on this host |

These are ten fixed published CF-existing targets, not a new temporal heldout sample or a full paper table.
All methods use the same model, candidate pools, native deletion semantics and per-target maximum count.
Actual deletion counts differ: QIEA-TGX (native CF): 3.9; GreeDy (native): 3.9; Random search (native, 500 draws): 2.7; CoDy (official search + QIEA/cap adapter): 2.3; Ours (QIEA-native port): 3.9.

QIEA, GreeDy and Random call unchanged native search functions. Random is best-of-500, not one random draw.
CoDy retains official tree search with a QIEA model/candidate connector and an explicitly capped temporal policy;
it is not a reproduction of CoDy's original backbone/candidate protocol. It favors small flipping sets.
TGNNSHAP's native feature/timing imputation connector is outstanding; a generic KernelSHAP substitute is not reported as TGNNSHAP.

Fresh-model replay passed for all 50 saved explanations, max probability error 0.
CoDy's capped connector, with cap inactive, matched the official temporal-search trajectory on the first fixed target.
Ours passed empty/singleton reconstruction checks on every target and saved joint selections before scoring.
Copied code/data hashes and absence of old-project runtime imports were verified.

Failures retained: initial missing-import setup; Random's first attempt failed only while serializing a NumPy scalar.
Random was rerun with the same seed/config after a JSON-only fix. Source searches and scores were not changed.
Do not tune this ten-target set to claim a blind win; any new Ours variant needs separate validation.

See audit.json, plan.json, per-method result files, and ../../qiea_native/PROTOCOL.md.
