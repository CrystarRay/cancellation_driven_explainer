# Fair comparison and limits

All methods use the same frozen original TGN, history cutoffs, target queries,
common history-only candidate pools, retain budgets and full native evaluation.
Geometry methods share singleton deltas/direct-read effects and exact search.
The mean+residual and mean+random controls have8 dimensions per read node;
mean_direction has1; full empirical span and raw target gradient are labelled
separately. Four random seeds are averaged per query, not selected by outcome.

Native MemExplainer is the original attribution flow and scalar KL selection
objective under this shared protocol, with an exact solver replacing MOSEK.
This is not a reproduction of every original paper training/evaluation choice.
Strict filtering and official-memory-only lookup are reported separately.

Timing includes fit measurements and selection, with shared warmup/tracing
reported separately. The geometry method uses additional probe queries and
is not matched to MemExplainer by compute budget. No speed advantage is assumed.

The training checkpoint is the prior validation-selected native checkpoint;
its documented training instability and limited training batches remain limits.
Three new timepoints provide broader test coverage but not three independent
training runs. Positive held-out links only; no task-accuracy claim.
