# Event gates → pre-logit AGOP: bounded native replay diagnostic

Start with `REPORT_ZH.md` after execution, then `RESULTS.json` and `per_case.csv`.
The scientific definition and frozen choices are in `PROTOCOL.md`; comparison
boundaries are in `COMPARABILITY_REPORT.md`.

This trial uses real Wikipedia events, a frozen native TGN, six reused targets,
eight events per target, and a keep-three budget. No model is trained. It does
not implement recursive feature-machine updates.

The gate a_e is an independent whole-event retention probability. The output
is the expected 172D pre-logit vector over native retained-history replays.
This multilinear extension exactly matches all binary retention decisions.
Its vertex derivative equals a paired event-present/event-absent replay
contrast. Thus this experiment does NOT claim to have implemented smooth
gates inside the native GRU, timestamps or neighbor sampler.

All initial matrices/scores/selections use only 37 histories retaining 6–8
events. After the selection lock, all histories are enumerated for evaluation
and gate audit. Each method's replay correction accesses just eight prespecified
keep-three outputs; the rest are used only in retrospective analysis/oracles.

## Reproduction

Environment used: `/home/chenruizhang/.conda/envs/TemGX/bin/python`, CPU, one
thread. Script defaults reference adjacent `old-camel` assets from commit
`6e411f1`; file paths and SHA-256 are recorded in `SOURCE_LOCK.json`. Frozen
model weights, the full dataset and state caches must be restored separately
on another machine. No network access is needed for execution.

Run from this repository root, preserving prior results if changing the code:

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/agop_event_gate_prelogit_v1/run.py prepare
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/agop_event_gate_prelogit_v1/run.py fit
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/agop_event_gate_prelogit_v1/run.py evaluate
/home/chenruizhang/.conda/envs/TemGX/bin/python explore_outputs/agop_event_gate_prelogit_v1/run.py report
```

The fit phase freezes all six selections before evaluation starts. Source and
selection hashes are verified in subsequent phases. `outcomes/*.json` preserves
the full native pre-logit/logit/probability table, not invented examples.
`fit/*.json` preserves every calibration response, Jacobian, AGOP, score and
prespecified correction proposal. Full enumeration is not a scalable selector.

Audits cover binary gate equality, vertex Jacobian equality, interior finite
differences, native repeatability, reference-cache parity and selection lock
integrity. `SOFTWARE_SMOKE.json` also verifies the joint quadratic score on an
exact linear toy and the scalar KL implementation before host measurements.
