# Scientific change log

- Researcher proposed AGOP event selection and accepted the history-compression
  pilot. Scope is a bounded candidate experiment, with no retraining.
- Anchor: `a992fd29c32f3b3c040c8c67c771d6f3d9c29e53`; existing isolated
  `old-camel` worktree. Original code and earlier results are unchanged.
- Interface audit found native `candidate_weights_dict` adds attention biases.
  Zero bias is not deletion. The proposed derivative therefore uses an explicitly
  defined multilinear extension of the native binary-deletion function.
- Bound the first experiment to 8 root-panel events per query, 20 Wikipedia
  targets, k=2/4/6; retain background history. Exhaustive 256-vertex tabulation
  makes this a transductive exact-estimator feasibility study.
- The full-matrix candidate and all controls were fixed in `PROTOCOL.md`
  before tabulation. `plan.json` records protocol and experiment-script hashes,
  targets/panels/support, verified release-asset hashes and environment versions.
- Four analytic checks verify multilinear derivatives (including binary
  boundaries), signed quadratic selection, diagonal selection and rank-one
  single-context geometry. These are implementation checks, not research wins.
- Bookkeeping clarification: the protocol's final budget sentence says 32
  expectation gradients/query. Execution computes those 32 sampled-context
  gradients plus one boundary gradient for the predefined ordinary-gradient
  controls, i.e. 33/query or 660 total. The extra boundary gradient uses the
  same table and incurs no additional native forwards. The frozen protocol is
  preserved; no contexts, targets or candidate settings were added after results.
- Native replay uses a separately loaded frozen model. It checks all distinct
  selected sets and empty/full panels, without retraining or changing the
  selection rule. Results and failed gates are retained as observed.
- The first replay completed its prediction checks but failed while writing a
  NumPy boolean to JSON. `audit.log` preserves that traceback. The first summary
  attempt consequently found no audit file. Cast the audit boolean and maximum
  error to Python scalars; rerun only replay and analysis. Candidate computation,
  metrics and target selection are unchanged. The exact measurement script is
  archived as `runs/pilot20/measurement_source.py`, matching the plan's original
  script hash; the passing audit records its own script hash.
- No automatic follow-up candidate or benchmark expansion is authorized by
  the outcome of this pilot. A new study would require a new frozen protocol.
