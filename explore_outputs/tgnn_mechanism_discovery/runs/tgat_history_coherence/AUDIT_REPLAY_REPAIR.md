# Independent audit replay repair (post-outcome, no experiment changes)

The originally frozen audit.py and its failed audit_output.txt are preserved.
The audit matched feature extraction, then incorrectly reused FULL-PANEL batched
local changes to reconstruct a rotation computed by experiment.py with a
SINGLE-EVENT batch. The same CPU float32 one-layer computation differs by small
roundoff across GEMM batch shapes: first Wikipedia/Reddit original endpoint-sum
replay discrepancies1.67e-6/5.36e-7; transformed sums4.44e-7/5.34e-8.
This is not a float64 Householder norm/Gram error.

Diagnosis source/output: diagnose_audit_replay.py / audit_diagnosis.txt.
The independent audit_replay_v2.py recomputes single-event local changes ONLY
inside nonlinear rotation replay, matching the recorded experiment batch shape.
Feature re-extraction still uses the full panel, as did locked preparation.
No tolerance, case, feature, prediction, label, coefficient, experiment source,
raw outcome, protocol, statistical test or gate changes. Both original sources
remain frozen and continue to pass provenance checks. The v2 audit is a disclosed
post-outcome engineering correction, not a pre-outcome scientific amendment.
