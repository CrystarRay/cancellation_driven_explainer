# Operational GPU allocation deviation before mechanism access

2026-10-16 UTC. Frozen scientific protocol/lock/source/assets/schedules/gates remain
unchanged. Initial array26389 requested H2003g71GB MIG; only task0 started. Slurm
node detail shows all four3g instances allocated and all four1g35GB instances free.
Calibration peak allocated CUDA memory is1.89GB, below the frozen8GB budget.

Cancel only the unstarted tasks1–5 and their pending dependent diagnostics, retain
all cancellation accounting, and resubmit the identical executable/tasks on
H2001g35GB MIG. Task0 retains3g71GB. This is a disclosed deviation from the exact
MIG type in the frozen protocol, using smaller resources, not a scientific
amendment or permission to alter any training/evaluation rule. Per-pair hardware,
initialization/inputs/dropout seeds remain matched; the independent checkpoint
RNG audit verifies that match. Hardware is recorded per trajectory. Different
seed pairs can use different MIG sizes, so exact numerical reproduction across
MIG types is not asserted. All gates and the complete seed set are retained.

Keep at most3 total simultaneous GPU training tasks: initial resubmission throttle2
while task0 runs, raise to3 only after task0 completes. Same20min/task limits.
No mechanism outputs had been computed when this decision was written; only
throughput and training/performance logs had been accessed. No dataset/seed/
checkpoint is chosen based on its eventual mechanism result.
