# TGN Memory–Neighborhood Interference Batch-100 report

The first 20 frozen ranks were discovery cases. Ranks 21–100 were the
prospectively registered holdout and were not used to set thresholds.

On the 80-case holdout, 76/80 absolute Memory Replay increments exceeded 0.01.
The median absolute increment was 0.1648 with bootstrap 95% interval
[0.1340,0.2218]. The regimes were:

| Regime | Holdout cases |
|---|---:|
| Compensation | 26 |
| Amplification | 37 |
| Direction reversal | 12 |
| Frozen-neighborhood null | 5 |

Both preregistered decisions passed: at least 60/80 material increments with a
median-absolute bootstrap lower bound above 0.05, and at least 10% each
compensation and amplification. All identity errors were zero.

The supported behavior is **Memory–Neighborhood Interference**: the same event
enters a frozen TGN through sampled-neighborhood and mutable-memory paths whose
effects can cancel, reinforce, reverse, or reveal one another. “Memory
Compensation” is only one regime, not the general law.

Scope: frozen final weights, all-zero initial memory, chronological replay with
the original event-ID batch boundaries. This is not training-memory
reconstruction and has not yet been replicated on another dataset/checkpoint.
