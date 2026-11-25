# E · Replay reuse and budget allocation

We compared fixed rounds, residual stopping and a one-backward bank initializer. The last option saved native replay during selection and incurred material panel error. At fixed aggregate compute, shifting one round to the two largest initial-residual queries worsened mean panel error on both development datasets. Prefix caching and native batching were available to all algorithms.

Four fresh development links per dataset, one frozen checkpoint per dataset and k = 4, 8, 16, 32. These are descriptive branch measurements. Stage-specific uncertainty is limited by the number of target links.

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | E_fast | 0.0401163 | 0.0770535 | 0.0340517 | 1 | 1 | 0.0204972 |
| reddit | E_short | 0.0144015 | 0.0985719 | 0.043227 | 16 | 1 | 0.0345555 |
| reddit | E_stop | 0.0124982 | 0.0966135 | 0.0441585 | 21.25 | 1 | 0.040173 |
| reddit | control | 0.0124367 | 0.0969607 | 0.0442398 | 22 | 1 | 0.0398118 |
| wiki | E_fast | 0.00768095 | 0.0310567 | -0.0453285 | 1 | 1 | 0.0728143 |
| wiki | E_short | 0.00322932 | 0.0322756 | -0.0423746 | 16 | 1 | 0.119114 |
| wiki | E_stop | 0.0029084 | 0.031163 | -0.0426612 | 19.375 | 1 | 0.127907 |
| wiki | control | 0.00283737 | 0.0315515 | -0.0426821 | 22 | 1 | 0.143517 |

| dataset | policy | panel | unseen | worlds |
| --- | --- | --- | --- | --- |
| reddit | adaptive | 0.0125458 | 0.0976303 | 22 |
| reddit | fixed | 0.0124367 | 0.0969607 | 22 |
| reddit | random | 0.0133015 | 0.0977137 | 22 |
| wiki | adaptive | 0.00306525 | 0.0333732 | 22 |
| wiki | fixed | 0.00283737 | 0.0315515 | 22 |
| wiki | random | 0.00306413 | 0.031747 | 22 |

[figures/08_worlds.png](figures/08_worlds.png) · [figures/09_latency.png](figures/09_latency.png)
