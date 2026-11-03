# Complete the mask-gradient correction: native rounding-bin ties

v1 passed all220 Reddit directions but only134/220 Wikipedia directions
(7/20 queries). No Wikipedia importance scores or removal outcomes were produced.
Preserve both v1 runs, including Reddit results; do not select between variants
by performance. Inspection of already-failing query156304 shows native fully
masked output bins offset from the mask by -2048,-1024,0,+1024. The two tied
maximum bins receive attention .5/.5 while vanilla derivatives remain huge;
their native finite-difference sensitivities are small. v1 covered only rows
whose output equaled the original mask exactly, so missed these rounding ties.
MASK_BIN_DIAGNOSIS.json preserves the source observation.

v2 generalizes the SAME engineering mechanism to every fully masked constant
finite float32 row below -1e9, including nonzero rounding bins. Keep its entire
native output exactly; stop its q/k derivative. Value gradients remain. This is
explicitly a local finite-precision derivative convention; discontinuous bin
crossings have no reliable smooth derivative and must still fail qualification.
No mask-value change, head reordering, weights, native forward or memory change.

Apply v2 to BOTH datasets, fixed same20 queries and9 methods, same seeds/budgets
and unchanged11-direction qualification/tolerances/step ladder. New runs_v2
plans include all inherited hashes plus this document, v2 code/runner/tests and
MASK_BIN_DIAGNOSIS.json. Never overwrite original or v1 failures. Prefer v2 for
the complete table irrespective of whether its importance scores increase or
decrease. Every gradient point must still produce exactly the native scalar
prediction. Native evaluator/replay always uses unmodified Host, correction off.

If v2 still fails, do not introduce a third derivative variant or loosen the
numeric tests. Execute all nine methods as descriptive unqualified outputs with
an explicit warning and retain validated nongradient baselines; do not make a
validated gradient-performance claim for such a setting. No outcome-driven
query filtering, ranking modification, tuning or larger target cohort.
