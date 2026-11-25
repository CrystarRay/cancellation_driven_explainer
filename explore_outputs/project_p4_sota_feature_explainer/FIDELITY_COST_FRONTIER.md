# Quality versus cost

A method is nondominated in this table if no full-cohort comparator has weakly smaller mean panel error, unseen mean error and warm latency and a strict gain in at least one. Signed suppression, tail risk and uncertainty remain separately reported. This is an empirical frontier on this machine and cohort. P4 appears on the Reddit frontier. Simpler methods dominate it on Wikipedia.

| dataset | method |
| --- | --- |
| wiki | P2 |
| wiki | gradient |
| wiki | matched |
| wiki | midpoint |
| wiki | owen_panel |
| wiki | wrap_gradient |
| wiki | wrap_midpoint |
| reddit | P4 |
| reddit | gradient |
| reddit | matched |
| reddit | midpoint |

## Matched logical evaluations

| dataset | metric | n | total | p4 | control |
| --- | --- | --- | --- | --- | --- |
| reddit | panel | 47 | 48 | 0.00789441 | 0.00739751 |
| reddit | unseen | 47 | 48 | 0.0494973 | 0.050753 |
| reddit | warm_s | 47 | 48 | 0.0414388 | 0.0403843 |
| reddit | suppression | 47 | 48 | -0.0311264 | -0.035224 |
| wiki | panel | 137 | 144 | 0.002018 | 0.00187697 |
| wiki | unseen | 137 | 144 | 0.0665908 | 0.0627142 |
| wiki | warm_s | 137 | 144 | 0.164012 | 0.15958 |
| wiki | suppression | 137 | 144 | -0.00249762 | -0.00254551 |

The equal-schedule control differed only in the starting mask. Some candidate masks coincide, so identical schedules sometimes use different actual worlds. Exact matches cover 137/144 Wikipedia cases and 47/48 Reddit cases. The simpler control had lower mean panel errors in each matched subset.

[figures/08_worlds.png](figures/08_worlds.png) · [figures/09_latency.png](figures/09_latency.png)
