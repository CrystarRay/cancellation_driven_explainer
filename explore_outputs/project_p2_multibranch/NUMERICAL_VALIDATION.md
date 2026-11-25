# Qualification and independent replay

| dataset | factual_error | fd_error | min_ref_separation |
|---|---|---|---|
| reddit | 1.19209e-06 | 0.000500464 | 0.519731 |
| wiki | 1.35891e-13 | 3.26224e-10 | 0.0375977 |

Each query context was replayed at the observed values. A random directional derivative was checked through the original historical rows with epsilon 1e−5 on float64 Wikipedia and 0.01 on native float32 Reddit. Exact cold Wikipedia replay starts at empty memory, restores native 200-event commits and recomputes the affected suffix. Independent Reddit verification mutates original edge rows in the unmodified host and restores them after scoring. Both returned masks and their complementary removals were independently re-evaluated on first, middle and last held-out links per available seed. The largest errors follow. [All live witnesses](tables/live_wiki.csv)

| dataset | keep_error | remove_error |
|---|---|---|
| reddit | 1.04308e-06 | 5.36442e-07 |
| wiki | 1.77636e-15 | 3.55271e-15 |

The post-freeze small Owen qualification enumerates 64 native worlds for three historical event groups of two coordinates. Exact credits distribute each legal outer-event and inner-feature order. Across eight query/checkpoint games the mean coordinate MAE was 1.03e−6 logits and the largest game-level MAE was 7.24e−6. Pinned author-solver errors are archived individually; sampling deviations are not singleton-effect errors. The integer binary-coalition diagnostic in the legacy Oracle uses fixed-width integers, so no uniqueness claim relies on that counter for 72 coordinates. The actual native cache keys use the full feature-row bytes. All categorical decisions use actual address tuples. [Sampled versus exact six-cell credits](tables/owen_small_wiki_11.json)

A development controller initially compared pandas series with different dataset index ordering. Explicit alignment repaired the decision routine before the pruning lock. A supplemental API validation import initially resolved to the S4 module. Giving the public P2 module a distinct name fixed it; selection code, cohorts, outcomes and thresholds were unchanged.
