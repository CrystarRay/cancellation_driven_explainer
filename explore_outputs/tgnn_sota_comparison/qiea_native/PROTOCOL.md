# QIEA-native deletion-only migration pilot

2026-10-18, fixed before search results. The researcher explicitly requested
copying the previous project's native framework, using its checkpoints, and
deletion only. Do not introduce addition or old operation-aware contributions.

Source: `sources/QIEA-TGX-native`, copied from the sibling project's QIEA-TGX
commit 8793d95bacd39881ca66ca45cdea90b1c272968f, including local run scripts.
COPY_MANIFEST.json hashes every copied file, including dereferenced data links.
The native source is unchanged. DEPENDENCY_MANIFEST.json records five missing
TGN import dependencies copied from the sibling T-GNNExplainer tree. common.py
maps legacy package names to these local copies. No other-project runtime
imports, checkpoint training, addition, or full benchmark are needed.

## Frozen pilot

Native TGAT Wikipedia checkpoint; native two layers and ten recent neighbors.
First ten rows of native `test_existed_cf_tgat_wikipedia.csv`, selected before
explanation outcomes. These are published benchmark targets, NOT a newly
certified temporal heldout set. The exact row list, hashes, candidate pools,
baseline predictions and caps are in runs/qiea_native_deletion_pilot10_v2/.
The earlier preparation directory is retained as a failed import attempt.

Use the native default sparse_ratio=0.1, factual=0, existed=1, func_index=1,
one QIEA agent and 500 iterations. Native search initializes its own RNG in
BaseExplainerTG._initialize; preserve this behavior. Set Python/Torch seed0
for reproducibility. CPU, one compute thread. Native H gate remains0.01;
this follows source code, not the differing paper hyperparameter.

Report `100*(p_full-p_deleted)` in percentage points, without clipping or
absolute value. Save and freshly replay the actual deletion set for every
target. All ten targets must complete; failed targets are not silently removed.
Raw outputs, actual sizes, query counts and prediction flips remain auditable.

Intervention is the native `edge_idx_preserve_list`: filter after recent-K,
compact retained neighbors into slots, pad the remainder, and do not backfill.
Do not replace this with the old DyGLib evaluator or our mechanism overlay.

## First completed-native functions and Ours port

- QIEA: call unchanged EA and Quantum_individual_optimizationA functions.
- GreeDy: call unchanged greedy_run; its cap rounds 0.1N, while QIEA floors
  0.1N. Record this native difference; do not claim exact matched cardinality.
- Random: native random_run_sp is best-of-500 random search, NOT one random
  draw. Its sampling excludes the upper endpoint; preserve and disclose this.
- Ours: qiea_native/ours.py aligns lower-layer responses by (node,time), sums
  singleton changes, runs original top attention and decoder, and greedily
  selects deletion sets by directional predicted logit change. At most the
  QIEA floor cap; select best predicted prefix including the empty set. This
  prefix rule is frozen here before results. No joint native search queries.
  Every target must pass empty/singleton native identity within1e-5. Persist
  selected sets before joint native scoring. Count lower-layer calls separately.

CoDy and TGNNSHAP(Event) remain required. They do not yet have verified native
QIEA connectors, so they must not receive invented scores or be called defeated.
Native-source results on differing budgets are migration diagnostics; a strict
common-budget headline needs explicit alignment. Ten targets do not prove SOTA.

No result-driven target, seed, budget, or Ours variant selection. Keep failures.
