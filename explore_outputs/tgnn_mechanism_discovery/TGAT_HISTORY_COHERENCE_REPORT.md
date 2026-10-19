# When: alignment and magnitude balance of local historical responses

2026-10-15. Prospective prediction gate: **FAIL**.
Separate exact nonlinear activation-rotation gate: **PASS**.
Both require their own criteria on BOTH datasets; neither rescues the other.

The positive finding is a controlled computational condition: aligning the
cross-endpoint historical changes increases exact nonlinear strong-cancellation
frequency at fixed packet norms and within-endpoint geometry. Reliable prospective
prediction beyond the existing controls is still not established.

| Dataset (100 queries each) | Eligible events | Raw score AUROC [95%] | Incremental Brier improvement [95%] | High-minus-low qualified activation contrast [95%] |
|---|---:|---:|---:|---:|
| Wikipedia | 1822 | 0.6875 [0.6519, 0.7204] | 0.0017 [-0.0000, 0.0034] | 0.2687 [0.1493, 0.3881] |
| Reddit | 978 | 0.6395 [0.5960, 0.6789] | 0.0002 [-0.0011, 0.0015] | 0.2941 [0.0882, 0.5000] |

The one fixed positive score is S=2max(D0 dot D1,0)/(||D0||²+||D1||²), with zero
for zero denominator. D0,D1 sum each physical packet's local one-layer B-deletion
history change by target endpoint, counting K/V once. High means aligned changes
of comparable magnitude. No full masked-query score, signed readout coefficient,
path effect, gradient or cancellation label enters S. It DOES require local
one-layer deletions: this is a model-assisted historical-response condition,
not a raw graph-only or free-to-compute historical attribute.

Old examined development cases motivate the hypothesis: same-endpoint/same-role
effective readouts have negative-cosine rate0; different-endpoint/same-role rates
are.987/.968. That descriptive role map uses B-dependent affine readouts and is
not itself a new-query predictor or universal necessity claim.

## Prospective prediction

Two pooled query-weighted logistic diagnostics are fitted on the old100+100 cases:
four original controls PLUS the earlier count-balance proxy, versus those five
inputs plus S. Training-only standardization, L2=.01,2000 fixed steps, no tuning.
The fitted standardized S coefficient is 0.290594.
Models, dataset-specific old-development median score thresholds, all200 test
features/predictions and rotation choices were globally locked before test labels.

The FIRST100 eligible unmatched cases in each fixed support-screening ledger form
the test. They are disjoint from old queries and the enrolled sampler-effect
cohort, but inputs have been screened. This is an outcome-unseen, previously
screened unmatched subpopulation, not wholly unseen inputs or an unconditional
TGAT query sample. All eligible B events are retained; selection uses no labels.
Report panel coverage and frozen group sizes in the machine-readable analysis.

Prediction pass requires raw positive S AUC>=.65 with lower95%>.5, incremental
query-mean Brier improvement lower95%>0 beyond counts+four controls, positive fitted
S coefficient,>=10 positive queries and>=20 queries in each fixed group, BOTH sets.
Whole-query10000 bootstrap draws, seed20261015, are descriptive under shared
history dependence. No sign inversion or alternative score search was used.
Both incremental Brier intervals include zero; Reddit's raw score AUC is also
below.65. These are failed prespecified prediction gates despite a positive
raw association, and remain failures without score/direction/threshold changes.

## Exact nonlinear computational intervention

Before labels, choose one eligible B/query by fixed endpoint magnitude potential,
not by effect sign or cancellation. Keep focal endpoint unchanged. Rotate every
physical local B-deletion change vector on the other endpoint by ONE orthogonal
Householder map: endpoint sum aligned with the focal sum (high) or opposite (low).
Every packet norm and intra-endpoint Gram matrix, path count, event membership,
direct B mask and unmasked baseline are preserved. Focal dp remains identical.
The complete trained nonlinear top attention/decoder is recomputed, with native
top-input clamp replays. This is not an affine outcome approximation.

| Dataset | Defined rotation cases | High-coherence qualified | Low-coherence qualified | Paired contrast |
|---|---:|---:|---:|---:|
| Wikipedia | 67/100 | 26/67 (38.8%) | 8/67 (11.9%) | 26.9 pp |
| Reddit | 34/100 | 15/34 (44.1%) | 5/34 (14.7%) | 29.4 pp |

Undefined cases lack two nonzero endpoint sums and remain in the original100-query
prediction/coverage record. The intervention inference concerns the67/34 defined
cases, one preselected B/query. Effects vary across cases; alignment does not
guarantee cancellation for any individual event.

Passing requires>=30 defined queries, mean(qualified_high-qualified_low)>=.05 and
paired bootstrap95% lower>0, BOTH sets. These are deletion-conditional activation
hybrids; naturally reachable histories are not guaranteed. A pass supports this
computation's sensitivity to cross-endpoint history-change alignment at fixed
magnitudes. It does not establish a natural-history causal law, explain how
training formed readouts, or make this TGNN-specific or new in the literature.
Prior overlap/count-balance/sampler feasibility failures remain recorded.

## Audit and evidence

4 dedicated coherence checks plus the92-check prior regression suite. Independent
native feature re-extraction on all400 development/test queries; independent
weighted refits, exact original qualification arithmetic, full cohort/lock/hash
checks, all defined native rotation replays and independent bootstrap statistics.
Smoke two queries repeat exactly. Float64 rotation Gram bound1e-10, float32 norm
bound1e-5; native clamp bound1e-5 and unmasked bound1e-6. CPU-only, no training,
checkpoint changes or vendor edits. Repeated candidate work remains exploratory;
passing fixed internal gates is not independent external replication.

The original frozen audit and failed log are preserved. A disclosed post-outcome
audit repair matches the runner's single-event local-mask batch during rotation
replay; the original audit mistakenly reused the feature extractor's full-panel
batch, creating float32 roundoff near1e-6. Experiment/features/outcomes, protocol,
tolerances and all gates are unchanged. See the [repair record](runs/tgat_history_coherence/AUDIT_REPLAY_REPAIR.md).

- [Frozen protocol](PREREG_TGAT_HISTORY_COHERENCE.md)
- [Analysis](results/tgat_history_coherence_analysis.json), [audit](results/tgat_history_coherence_audit.json)
- [Models](results/tgat_history_coherence_models.json), [global prediction lock](results/tgat_history_coherence_lock.json)
- [Implementation](runs/tgat_history_coherence/experiment.py), [original frozen audit](runs/tgat_history_coherence/audit.py), [corrected independent replay audit](runs/tgat_history_coherence/audit_replay_v2.py)
- [Commands](runs/tgat_history_coherence/command.sh), [run summary](runs/tgat_history_coherence/run_summary.json)
- [Figure PNG](TGAT_HISTORY_COHERENCE.png), [PDF](TGAT_HISTORY_COHERENCE.pdf)
