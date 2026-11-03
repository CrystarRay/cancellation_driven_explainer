# Diagnostic interpretation

AGOP change contains event-level sensitivity information on this development
panel, but its additional value over a simpler contextual-gradient statistic is
not established. Matrix-preservation selection remains unsupported.

For the original full histories, the mean within-query Spearman correlation
between AGOP-change scores and absolute single-event removal effects is 0.682
(query-bootstrap 95% interval 0.580–0.780). Contextual RMS-gradient scores reach
0.661. The paired difference is 0.021, interval −0.025–0.069. At size-6/size-4
histories the correlations are 0.692/0.726 for AGOP change and 0.710/0.739 for
RMS gradients; neither paired difference clearly favors AGOP change.

Thus the candidate's previous poor performance is not evidence that its event
score is unrelated to removal effects. It is also not evidence of a distinctive
AGOP benefit. Between 56% and 67% of the squared matrix difference, averaged
within queries at the three history sizes, follows from zeroing the removed
coordinate's row/column. Remaining changes are also present; this decomposition
does not prove why event scores work or fail.

For the EXISTING greedy objective, the reference is the original full matrix,
and the target is total output error relative to the full history. Within-step
proposal-score correlations average 0.431 across queries. The selected proposal
has the lowest actual error in 41/120 steps; mean one-step regret is 0.1116
logit. This identifies imperfect objective ranking within the same available
proposals. It does not show how much of final error is attributable to the
objective versus greedy search, or make the 0.431 directly comparable with the
local-event correlations, which have different reference histories and targets.

Controlled functions establish two distinct limitations. For
f=4b0−4b1+b2, individual removal effects are accurately ranked, but retaining a
high-sensitivity event alone yields error 3 while retaining b2 yields error 0:
set-level cancellation matters. For f=10b0(1−b1)+b2, b0 has zero effect in the
all-present history yet a greater averaged AGOP-change score than b2, whose
removal effect is 1: context averaging can reverse a local ranking. These are
counterexamples, not evidence that either is the unique TGAT failure mechanism.

The research implication is to require incremental value beyond contextual
gradients and explicit alignment with signed finite output changes before
scaling an AGOP selector. This diagnostic introduces no new selection method,
parameter tuning or benchmark expansion. All results reuse inspected targets
and a complete output table; independent predictive utility remains untested.
