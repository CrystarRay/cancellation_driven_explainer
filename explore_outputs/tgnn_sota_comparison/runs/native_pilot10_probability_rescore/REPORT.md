> **比较结论已撤回。** 本文件保留历史数值，不能作为“beat 原版/SOTA”的证据。见[协议审计](../native_pilot10_protocol_audit/REPORT.md)。

# Probability fidelity rescore

Post-hoc rescoring only; unchanged checkpoint, explanations, ten targets, seed 0, and 17.2013% deletion budget.
Primary formula: 100 × mean(max(0, p_full − p_removed)); positive-class link probability.
Values are percentage-point probability drops, not relative percentage reductions.

| Method | Clipped drop (%) ↑ | Signed drop (%) ↑ |
|---|---:|---:|
| ours | 52.1425 | 42.9515 |
| shapley_event | 6.9966 | 6.8335 |
| qiea | 4.1687 | 3.9832 |

Ours wins/ties/loses 7/1/2 against each baseline under the clipped probability metric.
The previous 10/10 win statement applies only to absolute-logit change.
Ours increases the positive-class probability on 3/10 targets; clipping scores these as zero.
This uses the TemGX README probability formula on the existing host deletion masks.
It does not reproduce the TemGX paper table. QIEA is the host-author integration.
No new search or parameter tuning; the frozen Ours variant was optimized for absolute-logit change.
Four requested baselines remain untested.
