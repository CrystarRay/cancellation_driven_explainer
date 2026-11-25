# Run P6 on the qualified research worktree

The native replay, cached committed states, original data, author attribution solver and predictor files are dependencies from prior experiments. P6 reuses those assets. The checkpoint paths and hashes are in the model manifest. The P5 reproduction guide identifies the native environment and earlier worktrees. Use the TemGX Python environment on this host, or set `S4_PYTHON` to the equivalent interpreter. [Models](locks/models.json) · [Earlier native dependencies and package versions](../project_p5_large_scale_feature_benchmark/REPRODUCE.md) · [Immutable selection configuration](locks/freeze.json)

## Check or serve an enrolled query

From the repository root

```bash
cd explore_outputs/project_p6_retained_state_search
./run.sh source/check6.py --check
./run.sh source/explainer6.py wiki 136842 --seed 11 -k 8 -d 1152 --out /tmp/p6_wiki_136842.json
```

The CLI performs live native computation and requires a new output file. To use the callable from this directory

```python
import sys
sys.path.insert(0, 'source')
from api6 import TemporalFeatureExplainerP6

explainer = TemporalFeatureExplainerP6(
    dataset='reddit', feature_budget=8, candidate_width=1152, compute_budget=19
)
answer = explainer.explain(562711)
print(answer['selected_features'])
print(answer['retention_results'], answer['removal_results'])
```

For another native target, supply a history enrollment dict containing `addresses` (ordered, distinct original event-ID/coordinate pairs), `fit_ids` (160 earlier fitting rows), `fit_reference_ids` (24 distinct projected fitting donors in selection order) and `unseen_ids` (eight independent earlier evaluation donors). The address count must match the chosen width. The public adapter resolves the actual query endpoints and timestamp from the frozen dataset, checks native reachability and chronology, and runs the frozen selector. The first two empirical fitting donors and the fitting mean form the optimization panel. Use `evaluate_unseen=False` to run panel-only verification. On custom enrollments the caller defines the historical candidate and reference populations. Supplying different populations changes the evaluation game. The on-demand adapter was tested against frozen registered selections and on a native query outside P6 enrollment for each dataset. [Public interface](source/api6.py) · [Contract tests](source/check6.py)

## Native reproduction in a new sibling directory

```bash
./reproduce.sh project_p6_replica
```

The wrapper rejects an existing destination. It first reproduces released P2/P4 outputs, locks structural sampling, checks gradients and evaluates the shared development proposal bank. It runs all six method branches, the tournament, combination, revision and pruning. It locks a policy before confirmation, then runs the independent benchmark, expensive comparator panel, native parity checks, cold workloads, figures, reports and release verification. Deterministic calculation workers share the native cache. The main pool defaults to 24 single-thread workers. Set `P6_WORKERS` lower for hosts with less memory. Timing, process memory, timestamps and file hashes containing timings vary by machine and concurrency. The delivered hash check authenticates the original evidence package, while reproduction checks numerical results using native precision tolerances. The reports include interpretation and rounded values from the original host.

## Evidence layout

- `locks/cohorts.json`, `locks/pools.json`, and `locks/references.json` give target links, original event IDs, ordered feature coordinates, reference donors and split roles. Earlier P5 histories are used only on development and release qualification.
- `runs/{stage}/{dataset}_{query}_{seed}_{width}/` contains complete selected masks, signed credit vectors where defined, search trajectories and native verification arrays. For an eligible index i, `events[cols[i] // 172]` and `cols[i] % 172` are its original event and feature address. The raw factual feature is `x[cols[i]]`. The index in metrics.csv points to the corresponding row of the keep and remove arrays. The eleven verification columns contain three panel outputs and eight held-out outputs.
- `tables/proposals_*.npz` holds the G1 common candidate swaps, factual/current forecasts, observed changes, fitting mask for local regression and structural identities.
- `worlds` includes differentiated history rows. `back` counts batch autograd calls, and `grad_rows` counts the differentiated rows. `selection_s` includes candidate construction inside the solver. `end_s` includes context, census, amortized reference setup, selection and verification with the existing shared corpus cache. Cold startup and repeated four-query workloads are measured separately.
- `tables/pairs.csv` reports P6 minus comparator, a 95% paired query bootstrap interval and a four-adjacent-link block sensitivity. Repeated widths, budgets and seeds remain grouped in their target link. The cost panel is smaller and reported descriptively.
- `examples/` contains exact outputs for the largest gain and loss relative to P2 at 1,152 cells, k=8 on each dataset. This retrospective example selection is solely for illustration. [Main report](REPORT.md) · [Research tree](RESEARCH_TREE.md) · [Figure index](FIGURES.md)
