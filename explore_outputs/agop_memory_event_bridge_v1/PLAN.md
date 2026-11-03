# Memory geometry → event subset: conditional feasibility pilot

Authorized scope: implement and execute a small Wikipedia/TGN event-retention
pilot using existing assets. This is method development, not a claim of
superiority to MemExplainer or a whole-history explanation benchmark.

## Frozen question and protocol

Can the changes in memory caused by individual historical events, measured in
an AGOP geometry, predict which jointly retained events preserve a query?

- Frozen Wikipedia TGN checkpoint and derivative convention from the existing
  memory experiments. No training, no new external dependencies.
- Start from the audited memory cache at event row 134000. Replay the next
  2000 events in the original 200-event batches. Query at the strict temporal
  boundary after those events, before any later event. All explanation inputs
  precede the query. Do not use the previous future-gradient AGOP caches.
- Twenty queries: the five existing structural anchor nodes, each paired with
  two historical neighbors and two historical nonneighbors. Partner selection
  uses only history and seeded order, not model outputs. An old excluded smoke
  anchor is used for engineering/numerical checks, outside the twenty queries.
- Each query has eight candidate events in this window. Prefer four events
  appearing in the query's native two-layer neighbor trace and four other
  events touching nodes in that trace; fill any shortfall with the most recent
  eligible events. All other historical events stay fixed.
- Retain 2/4/6 of these eight events; retain-4 is primary. Removed events are
  absent from both native memory replay and temporal-neighbor lookup. Older
  neighbors may refill sampler slots. No candidate or window is changed using
  prediction outcomes. This is conditional panel fidelity, not whole-history
  fidelity; also report empty-panel effects.

## Candidate algorithm (fixed before results)

1. Obtain the full-history query-time state. For each candidate event, replay
   its removal to obtain the memory difference and changed timestamps/history.
2. Measure its direct read-context logit change while holding full-history
   memory fixed. This includes temporal-neighbor and last-update changes.
3. At sixteen fixed historical-subset contexts (full plus fifteen seeded
   subsets), differentiate the SAME target logit with respect to query-time
   memory. These are within-query algorithm probes, not independent examples.
4. Form the empirical memory AGOP implicitly. Use the Gram eigendecomposition
   to get the leading eight directions without materializing a huge dense
   matrix. Primary method: rank-8 memory AGOP. All dimensions outside the
   window's touched-node memory rows have zero removal difference and can be
   omitted exactly from this surrogate.
5. For a removal set, add its singleton memory differences and direct-context
   changes. Minimize the averaged squared predicted logit change in the rank-8
   geometry over ALL subsets of the required size. This explicitly tests an
   additive approximation; it does not assume removal effects are additive.

Controls: full empirical memory AGOP; rank-1; diagonal augmented memory/readout
metric; signed mean-gradient joint; single-gradient joint; mean absolute event
response ranking; RMS event-response ranking; read-context-only joint;
recency; singleton native removal ranking; uniform random (exact mean over
all subsets of a given size). Same input history and candidate budgets.

All selections are saved and hashed before evaluating nonsingleton subsets.
The singleton-ranking control is allowed its eight singleton native forwards.
No method receives exhaustive-subset outcomes during selection.

## Evaluation and diagnosis

- Native selected-history probability difference and Bernoulli KL(original ||
  selected), lower better; absolute logit change as a diagnostic.
- Exhaustively evaluate all 256 candidate histories. Report the native oracle
  as an unattainable comparison ceiling, not an efficient baseline.
- Distinguish additive event-to-state error from metric error: also evaluate
  the same AGOP using each subset's actually replayed state difference and
  actual fixed-memory read-context change. This is an expensive diagnostic,
  not an outcome-informed replacement method.
- Report per-query results, paired differences, descriptive query-bootstrap
  intervals, win counts, and means by anchor. Shared state, anchors, and
  previously examined data make this exploratory; no population claims.
- Count all replay batches, forward/backward calls and timings, including
  context construction. No selective reporting by original confidence.

## Verification and stopping criteria

- Check panel-empty/full semantics, original batch boundaries, strictly past
  history, state restoration, finite values, and selection cardinality.
- Compare filtered lookup against a freshly built native neighbor finder;
  compare shortcut memory replay to native full embedding/update calls.
- Directional finite differences at two steps for the gradient convention;
  retain failures and stop the main run if the smoke has a resolved failure.
- Analytic tests for low-rank metric equivalence and exhaustive joint selection
  with cancellation; independently recompute scores and retained histories.
- CPU one thread; target <1 hour, ceiling 4 hours/16 GiB. No large benchmark
  expansion within this pilot. A negative result is a completed experiment.

Reuse prior caches read-only; write all new code/results here. Source/asset
hashes and a final artifact manifest provide a reproduction record.
