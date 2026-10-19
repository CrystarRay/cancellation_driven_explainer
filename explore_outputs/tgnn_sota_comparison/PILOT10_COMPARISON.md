# Bounded ten-target comparison

Historical protocol for the completed absolute-logit pilot. For the current
counterfactual comparison roster, including the explicitly requested CoDy, see
[COUNTERFACTUAL_PILOT_PLAN.md](COUNTERFACTUAL_PILOT_PLAN.md). The new protocol is
not yet executed; the old scores below must not populate its table.

User requested a quick comparison on the existing ten samples, without a full
benchmark. The completed Ours result is already known (8.89581241607666).
This is an exploratory comparison, not a new blind validation set.

Keep the existing held-out target file, completed TGAT checkpoint, frozen Ours
plugin, seed 0, native zero-mask evaluator, and threshold index 20 (17.2013%).
Do not tune Ours, select targets, or choose a threshold after baseline results.
Report arithmetic mean native absolute-logit Fidelity+, without a seed error bar.
All ten targets must succeed and original predictions must agree between methods.
Replay all saved explanations with the native evaluator before reporting.

First bounded runs: native TGNNSHAP event KernelSHAP (4400 samples unchanged),
and the host author's QIEA-TGX integration (500 trials and its 19 ratios unchanged).
Each has a 25-minute wall-time limit. No new backbone or explainer training, no
extra datasets, no five-seed evaluation. Job commands are recorded in
`runs/native_pilot10_baseline_jobs.json`.

The win criterion is a strictly greater mean on these same ten targets. This
does not imply winning on every target or on unseen targets. Incomplete methods
are not losses. CoDy and TemGX still need a verified interface to this backbone;
TempME and T-GNNExplainer lack compatible trained explainer assets. Therefore
beating the first two methods alone cannot establish beating all five requested
baselines. Preserve failures and the outstanding-method list in the report.
