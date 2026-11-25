# How much history reaches a prediction?

We traversed the full native computation for every enrolled target before measuring explanations. Wikipedia has a reverse directed acyclic graph of chronological GRU commits. A row connects to the previous recipient and peer states. Readout memory appearances seed the reverse traversal. Direct attention slots add event-feature uses even if the corresponding event never became the last pending message. Reverse descendant-set union counts the distinct query-relevant GRU states that can change under one raw event replacement. Multiplicity counts computational paths and can be much larger than that union.

The Reddit predictor has two attention layers. We followed root/source recursion and each time-conditioned neighbor recursion, including repeated uses of the same event. min_hop and max_hop refer to graph hops. appearances counts distinct computational occurrences, including a direct event reused in both root layers. There is no recurrent update depth on this model.

| measure | summary | reddit | wiki |
|---|---|---|---|
| history | min | 5.3135e+05 | 99913 |
| history | median | 6.004e+05 | 1.129e+05 |
| history | max | 6.6944e+05 | 1.2588e+05 |
| reachable | min | 43 | 48 |
| reachable | median | 189.5 | 28004 |
| reachable | max | 212 | 36870 |
| raw_addresses | min | 7396 | 8256 |
| raw_addresses | median | 32594 | 4.8166e+06 |
| raw_addresses | max | 36464 | 6.3416e+06 |
| capacity_eligible | min | 43 | 33 |
| capacity_eligible | median | 189.5 | 915 |
| capacity_eligible | max | 212 | 2009 |
| max_depth | min | 0 | 35 |
| max_depth | median | 0 | 417 |
| max_depth | max | 0 | 501 |

Here history is the visible chronological input to the qualified predictor. The history table separately counts all original timestamp-earlier raw CSV entries. Each structural row carries its age, timestamp, memory depth or attention hops, path count, direct appearances, injection count, affected-state count and local fan-out. On Wikipedia the affected-state count is a structural cost proxy, not a time estimate. Path multiplicities count all GRU-state paths rather than within-cell arithmetic paths. Independent event-by-event cone and depth checks are saved. [Original and native history counts](tables/history_coverage.csv) · [Route-specific distributions](tables/census_routes.csv) · [Depth distributions](tables/census_depth.csv) · [Independent structural check](tables/census_parity.csv)

[Figure 1](figures/01_census.png) · [Figure 3](figures/03_depth.png)
