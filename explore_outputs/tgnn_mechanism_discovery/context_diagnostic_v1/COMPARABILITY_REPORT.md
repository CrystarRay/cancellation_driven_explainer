# Comparison boundaries

All diagnostic predictors use the same frozen TGAT checkpoints, native history
mask semantics, baseline event set, context masks, query weights and endpoints.
Simple controls have less information than strength controls; only improvement
over strength controls supports the predefined incremental-value claim.

Each augmented predictor adds two baseline physical-route statistics. This
requires extra baseline interventions; no equal-compute or cheaper diagnostic
claim is made. Context outcomes are native forwards, never surrogate scores.
No retraining of TGAT, no feature editing, no task-label corruption.

This experiment does not compare QIEA, CoDy, GraphMask, GNN-LRP, MAGE or GraphSHAP-IQ.
It establishes or refutes a prerequisite utility hypothesis with simple controls,
not superiority to those methods. The scientific literature discussion remains
seed-level context rather than verified novelty evidence.

Rows share query, history and sometimes endpoint/event identity. Inference uses
query-cluster bootstrap; overlapping graph history limits independence. New
target/context exclusion is relative to recorded local cohorts, not a claim of
all prior use being detectable from arbitrary logs. Existing temporal model
training and historical test provenance are inherited, not re-certified here.

Final result: no incremental diagnostic-value gate passed. All four confidence
intervals for strength-minus-augmented MSE include zero. Do not report the Reddit
ridge +0.54% point estimate alone as a validated gain. One pre-outcome selection
amendment moved exclusions before endpoint choice because the original pool was
exhausted; it changes the conditional population and is not a replication of
historical-cohort prevalence. Every selected target remains recorded.
