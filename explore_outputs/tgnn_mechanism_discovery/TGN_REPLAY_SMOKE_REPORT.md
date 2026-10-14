# TGN chronological replay smoke report

Date: 2026-10-13. This report follows
`PREREG_TGN_REPLAY_SMOKE.md` and describes one implementation-validity case.
It is not a prevalence estimate.

## Outcome

The minimum TGN chronological replay pipeline passed every preregistered
identity gate on the frozen Wikipedia checkpoint.

| Gate | Absolute/max error |
|---|---:|
| Independent replay logit | 0 |
| Independent replay memory, timestamps, pending messages | 0 |
| Snapshot restore logit | 0 |
| Prediction-time memory mutation | 0 |
| Frozen-neighborhood materialized-memory identity | 0 |

The frozen tolerance was 1e-6.

## Controlled deletion smoke

- Target event: 1000.
- Deleted event: 993.
- Original chronological-replay logit: 2.6605401.
- Frozen Memory deleted-neighborhood logit: 0.2930070.
- Chronological Replay deleted logit: 0.8978126.

The neighborhood-only deletion contrast was -2.3675331. Propagating the same
deletion through memory replay added +0.6048056 relative to Frozen Memory, so
the total chronological deletion contrast was -1.7627275.

In this smoke case, memory replay therefore partially compensated for the
neighborhood-path deletion rather than amplifying it. The intervention changed
materialized memory for exactly two nodes, with global L2 difference 4.1948;
their last-update values also changed. This is an illustrative case, not yet a
confirmed Memory Compensation phenomenon, because the case was chosen only to
validate the pipeline and no frozen batch has been evaluated.

## Estimand and boundary

The experiment freezes the final learned parameters, resets memory to zero,
and replays the chronological stream in original event-ID batches of 200.
Deleting an event does not shift subsequent events across batch boundaries.
The checkpoint's stored memory is intentionally not used: it was generated
during training while parameters changed and is not a reproducible
counterfactual baseline under final weights.

Frozen Memory removes the event from recursive neighborhood lookup while
restoring original replay memory. Chronological Replay additionally omits the
event from the event stream and propagates the intervention through every
later memory update before the query.

## Reproduction

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python \
  -m sampling_cliff.tgn_replay_cli \
  --config configs/tgn_wikipedia_smoke.yaml \
  --output explore_outputs/tgnn_mechanism_discovery/results/tgn_replay_smoke.json
```

Unit and repository tests:

```bash
PYTHONPATH=src /home/chenruizhang/.conda/envs/TemGX/bin/python tests/run_tests.py
```

The run produced `results/tgn_replay_smoke.json`; 23/23 repository tests
passed.
