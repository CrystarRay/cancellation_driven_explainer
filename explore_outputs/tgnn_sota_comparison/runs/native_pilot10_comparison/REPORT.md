> **比较结论已撤回。** 本文件保留历史数值，不能作为“beat 原版/SOTA”的证据。见[协议审计](../native_pilot10_protocol_audit/REPORT.md)。

# Ten-target pilot

Native absolute-logit Fidelity+, higher is better; seed 0.
Same Wikipedia TGAT checkpoint and ten held-out targets; deletion budget 17.2013%.

| Dataset | Model | Ours | TemGX | TempME | T-GNNExplainer | CoDy | TGNNSHAP | QIEA-TGX |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | TGAT | 8.895812 | Not run | Not run | Not run | Not run | 3.204952 | 2.816480 |

Every reported result passed fresh native replay over all 520 evaluation points.
Missing methods are not counted as defeats; this is not a complete SOTA comparison.
TGNNSHAP is native; QIEA-TGX uses the TGNNSHAP authors’ integration.
