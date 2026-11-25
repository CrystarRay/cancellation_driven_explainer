# Final scientific and delivery audit

| Gate | Evidence and outcome |
| --- | --- |
| 0. Input provenance | Four JODIE original-model-input settings and two CollegeMsg derived representation settings. SNAP file inspected row by row; timestamps and the eight channel definitions are recorded. |
| 1. Predictor quality | All eight frozen snapshots passed the preregistered held-out AUROC and AP thresholds. Model hashes, logits, split cuts and training manifests are retained. UCI validation AP selected its checkpoints. |
| 2. Native intervention correctness | Sixteen development width/checkpoint numerical checks; six exhaustive 8-player Owen and greedy checks; 176 separate direct keep/remove checks on eight real examples. Maximum absolute example discrepancy 2.86e-06 logits. See the preserved initial Reddit TGN gradient failure and common corrected derivative. |
| 3. Baseline coverage | Full 24 links per cell for the lower-cost roster and exact singleton. Capped author Owen, its wrapper, one hierarchical permutation and both greedy directions were attempted across the whole grid. Higher-cap coverage is reported separately, including failed partial paths. |
| 4. Independent evaluation | Three frozen manifests reconstructed exactly. Distinct new link IDs verified against earlier releases. Twenty-four new targets per dataset, shared across architectures. Eight held-out donor vectors value-disjoint from all fitting vectors of this study on eligible channels. Four additional validation targets per dataset stayed outside confirmation. |
| 5. Cross-setting analysis | Separate four-cell raw table and two-cell derived table, with link-cluster intervals and six-block sensitivity. No global average of logit errors. Supplemental author completion was launched after the primary comparison and is exploratory. |
| 6. Publication | The editable report and deck, matching spoken script, callable, 20 vector figures, seven comparison tables, sources, measurements, manifests and archive checks are included. See the executed final-check log for the PDF page and numerical checks. |

## Numerical lineage

The current analysis checked 53,432 method/seed/query/width/budget records directly against their keep/remove arrays. The full P6 grid has 2,832 settings from 72 distinct temporal targets. Directory counts are {'low': 720, 'singleton': 720, 'cost': 44, 'expanded': 720, 'high': 44, 'completion': 720}. The two-link pilot is excluded from the merged table. Completion at multiple capacities remains labeled by capacity. The frozen search source hash is `c061c60d3d6a9f33f332980ce1833ee4dbd59a603112c49cd4cc428a883a012d`. Earlier P6-B checksums and the preceding release checker passed. Published scripts use the same table rows as the report. The bootstrap sensitivity table also gives 98.75% pointwise intervals for the four primary raw settings.

## Limits that affect interpretation

- New explanation IDs are independent of method development. Histories overlap chronologically. One Wikipedia endpoint pair occurred in P2 under a different event ID; the present query was retained as enrolled. None of the 276 test-link pairs in any dataset share an enrolled candidate event, although unedited historical ancestors can still overlap.
- The archived QIEA weights lack complete source training logs. Their held-out metrics use this study's chronological split and negative protocol, which can differ from published predictor evaluations. A new explanation cohort does not demonstrate that historical training never accessed a target.
- Chronological 24-link structural enrollment requires twelve recent shared reachable events. The native computations can propagate through older history; this is not an exhaustive explanation of all events. Raw candidate width can change both event and coordinate coverage.
- Derived UCI channels are edited at model input with downstream representations held fixed. The UCI predictors and their links can support representation claims only. Single-checkpoint cells limit generalization to training seeds.
- The 2,048 acquisition cap can prohibit the first greedy step or a full attribution vector. Full-budget raw forward greedy completed on two locked links, and backward greedy has incomplete or absent target masks. The 32,768-world author completion retained 8/192 sampling; increasing the cap permits the intended estimate and does not make finite samples exact Owen values.
- P6 fitting gains do not guarantee reference transfer or suppression. Intervals are pointwise unless explicitly labeled otherwise. Secondary win/loss counts are exploratory.
- Runtime includes shared-machine contention. Cold-process clocks can reuse the filesystem cache. Example native parity is sampled; the full result ledger was checked arithmetically from native logits. IG quadrature and sampled Owen have measurable approximation error. Singletons and signed slope estimates use different definitions.
- Native reproduction requires the listed external JODIE arrays, raw predictor weights, prior native environment and vendor code. The recorded-data analysis needs none of those binaries. Training and software import paths are documented in REPRODUCE.md.
