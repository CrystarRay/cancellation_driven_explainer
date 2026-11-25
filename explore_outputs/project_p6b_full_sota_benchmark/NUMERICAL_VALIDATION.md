# Numerical verification

G0 verified predictor hashes, frozen code and the existing P6 release. Fresh replay checked every returned distinct hard mask on 11 vectors and both interventions. Budget-specific methods sharing the same mask could reuse identical verification outcomes within a stage. Results exactly retain their registered indices and native event identity.

| dataset | contexts | max_archive_logit_difference | min_withheld_to_fit_L2 |
| --- | --- | --- | --- |
| reddit | 32 | 0 | 4.5299 |
| wiki | 96 | 0 | 0.43354 |

Central directional differences use three scales at factual and retained histories. Wikipedia uses 1e−3 to 1e−5 and Reddit 0.1 to 0.01 in unit-norm directions. Best absolute numerical discrepancies per case follow.

| dataset | d | state | error |
| --- | --- | --- | --- |
| reddit | 72 | factual | 6.0461e-06 |
| reddit | 72 | retained | 2.5185e-06 |
| reddit | 1152 | factual | 1.4183e-06 |
| reddit | 1152 | retained | 1.42e-05 |
| wiki | 72 | factual | 8.8589e-13 |
| wiki | 72 | retained | 1.2496e-12 |
| wiki | 1152 | factual | 1.7523e-12 |
| wiki | 1152 | retained | 1.0691e-13 |

Enumerating every outer order exposed a precision issue in the audit tolerance. Wikipedia maximum absolute error was 1.04e-15 and Reddit was 6.03e-07. The initial audit applied a float64 threshold to the float32 check. The rerun applies the already registered Reddit native tolerance of 2e−5. No solver, score or enrollment changed. Both audit logs are preserved.

[Cold native replay on new masks at all checkpoints](tables/cold_native.csv) · [Reference and replay checks per context](tables/numerical.csv) · [Released full-path finite differences](../project_p6_retained_state_search/tables/qualification.csv) · [Independent cold/batched replay](../project_p6_retained_state_search/tables/fresh_native.csv) · [Exact author check](tables/author_exhaustive_orders.json)
