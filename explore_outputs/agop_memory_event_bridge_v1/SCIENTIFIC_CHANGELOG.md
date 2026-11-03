# Changes

The first smoke completed engine and derivative computations but failed while serializing a NumPy boolean. The partial output/log are preserved in failed_serialization_attempt/. The fix explicitly converts finite-difference scalars/flags to Python types. No method, case, tolerance or metric was changed.

The initial fit stopped on query 5 before subset evaluation: weak Gram eigenmodes yielded orthogonality error 5.45e-8 above the existing tolerance. Preserve the failed attempt. Apply reduced QR to the recovered basis to restore orthonormality without changing its span, rank rule, selectors, cases or metrics. Add an ill-conditioned low-rank test and rerun qualification/fit under an amended source lock.

Final checks: 56/60 main finite differences passed under unchanged thresholds; two query failures remain in the primary 20-query analysis. A post-hoc step sweep and an 18-query sensitivity table were added without changing selectors or primary results. An unused, shadowed run-module import in the follow-up script failed before any computation and was removed; its error log is retained. Direct SVD agrees with all 5120 rank-8 surrogate scores (max error 1.07e-14).
