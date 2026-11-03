# Independent AGOP versus native MemExplainer attribution

Native MemExplainer topology attribution, memory-backtracking, normalization and decoder attribution are unchanged. The host is the official one-layer graph-sum TGN trained by its original script/configuration. The original scalar-KL subset objective is solved by a verified exact finite search instead of unavailable MOSEK. This is a native-attribution comparison under a new shared evaluation protocol, not an untouched full-script/paper reproduction.

Twenty locked positive test links, twenty distinct source nodes; candidate counts min/mean/max = 10/24.35/67. Candidates are the complete native attribution support, shared with AGOP. Retain1–5; primary3. All unselected history is removed from memory replay. Earlier warm-up memory is not kept in selected-history evaluation.

Official-config training completed 24 epochs, selected epoch 3 by validation AP=0.786711; official-script test AP=0.755716. The supplied training config uses only100 batches per epoch; training became unstable after the early best epoch. These results are conditional on this checkpoint and do not establish a strong trained benchmark.

## Mean probability difference (lower is better)

### strict

Strict filters both replay and neighbor lookup. Official-memory-only keeps the original neighbor lookup while replaying selected events.

|Method|Keep1|Keep2|Keep3|Keep4|Keep5|
|---|---:|---:|---:|---:|---:|
|agop_rank8|0.319126734|0.295710095|0.28418088|0.240889697|0.197676861|
|agop_full|0.319126734|0.293136268|0.277225653|0.242687767|0.200109568|
|mean_gradient|0.320366088|0.278845978|0.297730978|0.260257952|0.185018608|
|memexplainer_native|0.340303343|0.330210674|0.301958628|0.273015507|0.269580617|
|recency|0.347537339|0.342063081|0.331738096|0.340537196|0.318961577|

Primary keep3:

|Method|Probability difference|KL|Logit difference|
|---|---:|---:|---:|
|agop_full|0.277225653|0.283375034|5.8692976|
|agop_rank8|0.28418088|0.287967771|5.91619022|
|mean_gradient|0.297730978|0.302382196|5.97841111|
|memexplainer_native|0.301958628|0.320741574|5.994983|
|recency|0.331738096|0.422795665|20.8554438|

AGOP rank8 paired comparisons at keep3:

|Comparator|Wins|Ties|Losses|
|---|---:|---:|---:|
|memexplainer_native|8|1|11|
|mean_gradient|7|7|6|
|agop_full|0|18|2|
|recency|12|0|8|

### official_memory_only

This secondary intervention follows the original script’s neighbor-lookup behavior; it is not strict event removal.

|Method|Keep1|Keep2|Keep3|Keep4|Keep5|
|---|---:|---:|---:|---:|---:|
|agop_rank8|0.189512546|0.105911675|0.119190467|0.125594506|0.0799491078|
|agop_full|0.189512546|0.100838214|0.117930474|0.123226794|0.084467842|
|mean_gradient|0.17925885|0.10476057|0.10258741|0.106157561|0.100432079|
|memexplainer_native|0.174283006|0.136481593|0.134029709|0.124746243|0.125975404|
|recency|0.184070663|0.163013455|0.158027709|0.145214018|0.134155724|

Primary keep3:

|Method|Probability difference|KL|Logit difference|
|---|---:|---:|---:|
|agop_full|0.117930474|0.0742152515|1.22794161|
|agop_rank8|0.119190467|0.0720783998|1.25152773|
|mean_gradient|0.10258741|0.0596935759|1.18612654|
|memexplainer_native|0.134029709|0.096630447|1.38874947|
|recency|0.158027709|0.111125504|1.35961743|

AGOP rank8 paired comparisons at keep3:

|Comparator|Wins|Ties|Losses|
|---|---:|---:|---:|
|memexplainer_native|10|1|9|
|mean_gradient|5|7|8|
|agop_full|1|18|1|
|recency|15|1|4|

## Qualification and limitations

- Native attribution/prediction maximum logit discrepancy: 1.14e-13.
- Maximum contribution conservation residual including padding: 3.81917e-13; after official padding-event removal: 2.8785. Do not treat the latter as guaranteed zero.
- Native ordinary-autograd directional differences: 60/60 passed the predeclared tolerance. No attention-gradient patch was applied.
- The random-weight smoke assertion on conservation after padding-event removal failed and is preserved in qualify.log/NATIVE_QUALIFICATION.json. The native code discards event0; subsequent reporting distinguishes pre/post-padding residual rather than modifying attribution.
- Native source files remain unchanged. Original per-query attribution body is saved verbatim. Memory-update shortcut is qualified against complete native execution; all selected-history evaluations use the complete native forward/update path.
- AGOP uses actual singleton-removal memory deltas,16 context gradients, a candidate-base offset and a width128 beam. This is a local/additive approximation and approximate subset search. Finite large deletions need not match its score.
- Both methods use the native candidate pool, which favors MemExplainer coverage. This compares selection/attribution on a common pool rather than independent candidate discovery. No native contribution values enter AGOP.
- Official-memory-only results share the same prelocked selections as strict evaluation; AGOP was constructed for the strict primary objective, not tuned to the secondary intervention.
- Twenty positive queries, one dataset/checkpoint/seed and one shared history prefix. Query rows are not independent population samples; no paper-level superiority claim is justified.
- Full/rank8 and mean-gradient controls are required to distinguish geometry from simpler first-moment information. Computation budgets differ; report measured costs without claiming controlled runtime superiority.

Artifacts: full_table.csv, aggregate_table.csv, paired_comparisons.csv, comparison.png/pdf, CASES.json, MODEL.json, SELECTION_LOCK.json, SOURCE_LOCK.json, FINITE_DIFFERENCES.json, EVALUATION_AUDIT.json.

## Independent candidate provenance and posthoc audit

`structural_candidates.py` builds the common candidate sets using event endpoints, timestamps and the last-message dependency structure only, without a checkpoint or any attribution. All20 supports exactly match native MemExplainer (CANDIDATE_AUDIT.json); AGOP reads this independently generated CANDIDATES.json. Candidate scope remains matched to the native method, but AGOP does not require running its attribution algorithm. See CANDIDATE_PROVENANCE.md.

At keep3 under strict removal, full AGOP versus native MemExplainer has9 wins,1 tie,10 losses; the mean probability-error improvement is0.024733 while the median difference is+0.011860 (positive favors MemExplainer). Mean gains therefore do not establish consistent per-query superiority. Under official-memory-only evaluation full AGOP has11 wins,1 tie,8 losses; mean gradient has the lowest keep3 mean error.

Two queries have nonzero discarded padding relevance. A posthoc sensitivity table over the other18 cases preserves the mean-error ordering of full AGOP versus MemExplainer, but does not change the20-query primary table. See POSTHOC_SENSITIVITY.json. This is descriptive, not a significance test.

Inference timing in COSTS.json separates shared native tracing/topology setup from per-query backtracking/decoder attribution. AGOP timing includes all three variants, finite-difference diagnostics and fit-artifact serialization. These timings are not a matched-compute benchmark.
