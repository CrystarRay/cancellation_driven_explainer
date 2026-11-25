# C · Differentiable cardinality-constrained masks

Three native projected gradient iterations optimize the soft retained input in the capped simplex. The proximal variant pushes weights toward zero or one. A second seeded initialization tests stability. Each mask is hardened to exactly k features. Exchange after hardening repairs some poor starting masks, but consumed 34 selection worlds and remained weaker than the discrete control. The continuous-to-discrete discrepancy was especially large on Reddit. We ended development of stochastic relaxations at this gate.

Four fresh development links per dataset, one frozen checkpoint per dataset and k = 4, 8, 16, 32. These are descriptive branch measurements. Stage-specific uncertainty is limited by the number of target links.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | C_hybrid | 0.0263921 | 0.110222 | 0.0421348 | 34 | 4 | 0.0715869 |
| reddit | C_project | 0.100008 | 0.145248 | 0.0538221 | 28 | 4 | 0.0671118 |
| reddit | C_prox | 0.0988292 | 0.143714 | 0.0552933 | 28 | 4 | 0.0679435 |
| reddit | C_seed2 | 0.0996478 | 0.145892 | 0.0527871 | 28 | 4 | 0.0675352 |
| reddit | control | 0.0124367 | 0.0969607 | 0.0442398 | 22 | 1 | 0.0398118 |
| wiki | C_hybrid | 0.00540378 | 0.0504047 | -0.0438268 | 34 | 4 | 0.229675 |
| wiki | C_project | 0.0245252 | 0.0719315 | -0.0651209 | 28 | 4 | 0.208532 |
| wiki | C_prox | 0.0247779 | 0.0732484 | -0.0637409 | 28 | 4 | 0.210934 |
| wiki | C_seed2 | 0.0262785 | 0.0625715 | -0.065191 | 28 | 4 | 0.21185 |
| wiki | control | 0.00283737 | 0.0315515 | -0.0426821 | 22 | 1 | 0.143517 |

| dataset | method | soft | rounded | backwards | saturation |
| --- | --- | --- | --- | --- | --- |
| reddit | C_hybrid | 0.0430222 | 0.0263921 | 4 | 0.078125 |
| reddit | C_project | 0.0430222 | 0.100008 | 4 | 0.078125 |
| reddit | C_prox | 0.0386181 | 0.0988292 | 4 | 0.111111 |
| reddit | C_seed2 | 0.0444085 | 0.0996478 | 4 | 0.0885417 |
| reddit | mask | 0.0780114 | 0.112675 | 4 | 0.046875 |
| wiki | C_hybrid | 0.0228529 | 0.00540378 | 4 | 0.0208333 |
| wiki | C_project | 0.0228529 | 0.0245252 | 4 | 0.0208333 |
| wiki | C_prox | 0.0212076 | 0.0247779 | 4 | 0.0269097 |
| wiki | C_seed2 | 0.0234843 | 0.0262785 | 4 | 0.0225694 |
| wiki | mask | 0.0352816 | 0.0336395 | 4 | 0.00868056 |

[figures/12_masks.png](figures/12_masks.png)
