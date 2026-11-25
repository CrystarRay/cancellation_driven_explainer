# Reproducing the P5 benchmark

Use the repository worktree containing the P, P2, P3, P4 and H1 experiment directories under `explore_outputs`. The native drivers also read the frozen checkpoints, original data, author solver and prefix caches from the earlier research worktrees. The checkout alone does not contain those external binary assets. The checkpoint manifest gives the paths, hashes, native precision and prior source revision. The release records Python package versions and both the prespecified selector hashes and the delivered benchmark source hashes. [Model manifest](CHECKPOINT_MANIFEST.json) · [Environment](locks/package.json) · [Pre-confirmation lock](locks/test.json) · [Release inventory](locks/delivered_files.json)

## Read-only verification and example

From the repository root, run

```bash
cd explore_outputs/project_p5_large_scale_feature_benchmark
./run.sh source/release5.py --check
./run.sh source/case5.py wiki 130944 11 1152 8 --method P4
```

The second command decodes one saved native explanation. It joins the actual mask to original event IDs, coordinate indices, timestamps, route, factual value, fitting mean, signed credit, and the independently measured keep/remove logits. Use the same command with another row from the main measurement table to inspect that case. Set `--cohort cost` to inspect an expensive comparator. The four example JSON files illustrate the best and worst P4-minus-P2 panel differences at width 1,152 and k=8. They were chosen for illustration after testing. [All measurements](tables/all_measurements.csv) · [Example](examples/wiki_loss.json)

To run the unchanged selector on the corresponding live native historical game and recompute the selected subset's final outcomes, run from this directory

```bash
./run.sh - <<'PY'
import sys
sys.path.insert(0, 'source')
from run5 import init, read, pools, load_game, wrap, withheld

init()
record = next(r for r in read('QUERY_COHORTS.json') if r['dataset'] == 'wiki' and r['query'] == 130944)
game = load_game(record, 11, pools()['wiki', 130944]['1152'])
selected, trace, _, signed = wrap(game, 8, 'P4')
selection_counts = game.counts().copy()
refs = withheld(game)
keep = game.evaluate([selected], refs)
remove = game.evaluate([selected], refs, False)
print([(int(game.events[game.cols[i] // 172]), int(game.cols[i] % 172), float(signed[i])) for i in selected])
print('selection counts', selection_counts, 'keep', keep, 'remove', remove)
PY
```

## Full native rerun

The following command creates a new sibling output directory and rejects a preexisting destination.

```bash
./reproduce.sh project_p5_replica
```

The script runs the published examples, query enrollment, full dependency census, strict reference selection, numerical qualification, signal audits, development thresholds and locked confirmation. It then runs the high-cost method panel, separate depth and relative-budget diagnostics, cold-process checks, four-query serving workloads, statistical analyses, plots, reports and release checks. Each stage has its own log under the new directory. Run with `S4_PYTHON` set to a compatible interpreter to override the default TemGX environment. The archived native scripts reference the earlier worktrees by path. Restore these assets with the recorded hashes before relocating the benchmark. This project requires no predictor training.

The main benchmark used 28 worker processes and the expensive panel used 16. Each process has one native math thread. Set `P5_WORKERS` and `P5_COST_WORKERS` to reduce the simultaneous memory requirement on smaller hosts. The census and diagnostic phases use between two and eight workers. Runtime, RSS, latency frontiers, timestamps, and machine-specific reports will vary across runs. The release hash inventory verifies one delivered package. Compare numerical selections and logits across reruns, using the recorded model-specific tolerances. [Qualification](NUMERICAL_VALIDATION.md) · [Numerical checks on fresh links](tables/independent_native.csv)

## Evidence layout

- `census/{dataset}_{query}.csv.gz` holds one row per reachable event, including its depth, timestamp, native route and path counts.
- `runs/{phase}/{dataset}_{query}_{seed}_{width}/` contains the checkpoint identity, selected indices, signed credits where defined, traces, native masks, factual values, reference IDs and keep/remove logits. Attribution and intervention information can be joined using the method tag and the native mask index.
- In each `native.npz`, `cols[i] // 172` indexes the historical event and `cols[i] % 172` gives its original feature coordinate. The 11 verification columns are the three panel values followed by eight held-out values. The full reference array also includes fitting values available to the selector. Reddit seed 0 denotes the single qualified checkpoint.
- `worlds` includes every selection history row, including differentiated rows. `grad_rows` and `back` report differentiated worlds and batched backward invocations. The separate 22 verification worlds per selected set are charged outside selection. The corpus cache construction cost, cold-process tests and actual shared verification workload are reported separately.
- `tables/core_frontier.csv` gives per-case nondominance among the 11 full-cohort methods jointly on panel error, unseen error and measured preparation-inclusive time. `tables/frontier.csv` extends the comparison to expensive competitors on the smaller cost panel. These frontiers describe realized outcomes. A serving policy cannot use the held-out losses to select a method.
- `source/analyze5.py` performs matched link-level aggregation, cardinality and panel-logit checks. `source/fig5.py` regenerates the 20 empirical figures from the tables. `source/report5.py` builds the reports and includes the interpretation of the original run. [Figure index](FIGURES.md) · [Complete research tree](RESEARCH_TREE.md)
