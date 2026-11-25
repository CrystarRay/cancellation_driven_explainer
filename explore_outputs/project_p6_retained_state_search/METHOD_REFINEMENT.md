# Reallocating the second starting-set evaluation

| dataset | method | panel | unseen | suppression | worlds | back | grad_rows | end_s | peak_kib |
|---|---|---|---|---|---|---|---|---|---|
| reddit | one_start | 0.12807 | 0.55759 | 0.014257 | 18 | 1 | 3 | 0.16205 | 1.8695e+06 |
| reddit | plus_D_double | 0.13629 | 0.55765 | -0.0013134 | 18 | 1 | 3 | 0.1655 | 1.8695e+06 |
| wiki | one_start | 0.14508 | 0.23446 | 0.36454 | 18 | 1 | 3 | 0.9523 | 1.98e+06 |
| wiki | plus_D_double | 0.14746 | 0.23618 | 0.3643 | 18 | 1 | 3 | 0.95383 | 1.9798e+06 |

The reference-specific signed initializer was strong, but its magnitude fallback competed with exchange candidates for the fifth available mask. Revision 1 retained only the signed start and evaluated two candidates in each subsequent batch. This reduced native panel error on both selection datasets at the same number of model worlds. No second refinement was needed. [Earlier variants](locks/refine.json)
