# Frozen signed-pair method on eligible remaining targets

2026-10-17. The prior all60 validation protocol failed on input feasibility
before reading any pair outcomes: Wikipedia target17069 has fewer than six
distinct one-hop historical events (59/60 eligible); Reddit has60/60 eligible.
The failed protocol/source/trace are preserved and remain a failed feasibility
attempt. This is a new, prospectively outcome-locked eligible-target validation
of the pilot's **unchanged** method. No target replacement or model-score-based
screening. Apply the exact same six-event input eligibility to every remaining
public QIEA-TGX TGAT target. Coverage >=57/60 (95%) in each dataset is required
for a bounded eligible-target result; report the full60 denominator and every
excluded ID. This feasibility threshold is set after inspecting input coverage,
before selection/pair outcomes. It does not repair the old all60 protocol.

Reuse byte-for-byte frozen pilot `experiment.py`: released TGAT weights/K10,
two-endpoint recent event pool, native baseline plus six singleton queries,
one-layer local response/top surrogate pair interaction, additive comparator,
factual/counterfactual selection, exact tie rules. Copy pilot analyze/audit
formulas with only result directory and actual eligible query count varied.
No explainer training, method tuning, metric changes, pair budget changes or
seed changes. Recompute all method choices on eligible holdout targets and seal
both dataset selection files before native pair outcomes. Target sets must be
disjoint from the pilot40 and source/asset/source-code hashes frozen first.

Same independent three gates as pilot, each on BOTH datasets with query-unit
bootstrap10,000 seed20261017: pair-logit MAE improvement, factual selected-pair
probability-error improvement, counterfactual selected-pair signed probability-
gain improvement. Mean and95% bootstrap lower bound must both exceed zero.
Broader bounded claim requires pair-MAE plus either explanation gate. Retain
full raw results, flip rate, same-pair rate, first2 native pair replays/dataset,
run times and the failed all60 attempt. Do not pool pilot+validation for gate
rescue. A positive result is conditional on six-event eligibility, not proof
for the excluded query or all public targets. External QIEA/TempME/T-GNNExplainer
scores and larger subgraphs remain noncomparable.

At most two concurrent CPU dataset jobs, one compute thread/job,20min/job;
analysis/audit20min CPU. No prior evidence/source/vendor/model edits. If gates
fail, report failure with no tuning on these targets.
