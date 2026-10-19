# Frozen-method validation on remaining public TGAT targets

2026-10-17. The first40-target/dataset signed-pair pilot already passed
pair-MAE and counterfactual selection gates, failed the factual gate. This
validation uses exactly the remaining60 targets/dataset from the same
QIEA-TGX public `test_existed_fac_tgat_{dataset}.csv` tables, ordered by the
pilot's frozen SHA256 priority. No method, candidate-pool, sign convention,
baseline, selection rule, threshold or metric is changed after seeing the
pilot. All six candidates must exist per query or validation feasibility fails;
no replacement target or outcome-based filtering. Pilot targets are excluded
and target IDs must be disjoint. Source and asset hashes plus new plans are
locked before any explanation output. This is target holdout within one public
benchmark list, not another dataset or external-method comparison.

Reuse byte-for-byte frozen
`runs/tgat_signed_pair_explainer/experiment.py` for scoring/selection and
`runs/tgat_signed_pair_explainer/analyze.py` formulas. Only file paths and
query count60 replace pilot values. Reuse the same released TGAT models, K10,
strict-prior fixed root windows, six recent one-hop candidate events, six
native singleton calls, first-layer local response/top surrogate correction,
15 pair predictions, factual/counterfactual pair selection and tie rules.
Selections for BOTH datasets must be sealed before any native pair outcome.
Then compute all15 pairs/query natively. Full effect labels and selection
comparison use only saved raw logits.

Validation reports the same three independent query-bootstrap10,000 gates,
seed20261017, now with60 query units/dataset: pair-logit MAE improvement,
factual selected-pair probability-error improvement and counterfactual
selected-pair signed probability-gain improvement. Each requires mean>0 and
95% query-bootstrap lower>0 on BOTH datasets. The pilot's broad candidate
criterion remains pair-MAE plus either explanation gate. Also retain flip
rates, means, oracle gap, same-pair fraction and runtime; no selective
subgroups rescue a failed gate. Confirm result sign by independent audit and
first2 fixed-query native pair replays/dataset (60 fresh pair logits).

At most two concurrent CPU dataset jobs, one compute thread/job,20min/job;
analysis/audit20min CPU. No new model/explainer training; no edits to old
experiment, model/vendor/source or evidence bundles. If the holdout fails,
report it plainly and do not retune on these targets. Even if positive, the
claim remains limited to six-event pairs on released TGAT with this deletion
semantics; comparison to QIEA/TempME/T-GNNExplainer at matched protocol and
extension to larger subgraphs or TGN are separate work.
