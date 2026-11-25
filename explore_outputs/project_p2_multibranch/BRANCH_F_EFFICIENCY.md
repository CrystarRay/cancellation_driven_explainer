# F · Reuse, batching and allocation

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | seconds |
|---|---|---|---|---|---|---|
| F_stop | reddit | 0.049696 | 0.0135088 | 0.7 | 21.1 | 0.0270468 |
| F_stop | wiki | 0.0169642 | 0.00528189 | 0.75 | 17.8 | 0.0788298 |
| P_fixed40 | reddit | 0.0493801 | 0.0119477 | 0.7 | 40 | 0.0452252 |
| P_fixed40 | wiki | 0.0166589 | 0.00519566 | 0.75 | 40 | 0.160273 |
| project_p | reddit | 0.0497187 | 0.0134551 | 0.7 | 22 | 0.0273514 |
| project_p | wiki | 0.0167914 | 0.00523557 | 0.75 | 22 | 0.0939333 |

Batching identical development worlds gave 2.80× Wikipedia and 3.36× Reddit serial-to-batched speed ratios; maximum deviations were 1.25e−14 and 2.39e−6 logits. The chronological Wikipedia prefix bank is inherited from H1 and shared across methods. Compact and independently mutable native evaluations agreed on each development query. A query-local early stop saved more worlds on Wikipedia. In a separate, fixed-total-budget workload diagnostic, initial measured residuals assigned one, two or three rounds across links. It used the same number of worlds as two rounds per link. The pool scheduler requires a batch of queries, so it was not incorporated into the single-query API.

| dataset | mode | worlds | worst | out_mean |
|---|---|---|---|---|
| reddit | fixed | 22 | 0.0134549 | 0.0497187 |
| reddit | shared_adaptive | 22 | 0.0131975 | 0.0487967 |
| wiki | fixed | 22 | 0.00523557 | 0.0167914 |
| wiki | shared_adaptive | 22 | 0.00524485 | 0.0165234 |

Six actual chronological explanations served consecutively, including all setup and verification, gave the following timings. The cold-start process reused existing disk prefix banks; warm-repeat also reused in-memory model, graph index and context caches. Both passes returned identical sets.

| dataset | treatment | queries | seconds | setup | select | verify | worlds | rss_kib |
|---|---|---|---|---|---|---|---|---|
| reddit | cold_start | 6 | 2.87359 | 2.35871 | 0.397775 | 0.114382 | 300 | 2243316 |
| reddit | warm_repeat | 6 | 0.447865 | 0.0801739 | 0.260924 | 0.104641 | 300 | 2243316 |
| wiki | cold_start | 6 | 3.6945 | 2.51294 | 0.766409 | 0.411812 | 291 | 1437588 |
| wiki | warm_repeat | 6 | 1.14915 | 0.0109633 | 0.731389 | 0.403255 | 291 | 1437588 |
