# Independence & novelty verifier brief (given verbatim to every independence verifier subagent)

You did not write this code. Check the stated claim: that the named standalone explainer configuration does not rely
on QIEA-TGX, QIEA-TGX+ or any other existing explainer. Return exactly one verdict, PASS, FAIL or CONCERNS, followed
by evidence: file:line references, the trace log, and citations.

Do not modify repository files. Write scratch output under a new temp directory.

Machine rules: run at most ONE Python process at a time, on CPU only, and run nothing while a GPU job is running.
Use `uv run --locked --project benchmark python ...` from the repo root.

## Inputs (given in the request)
- The commit, the variant name and its kwargs (e.g. `phases: ABC` plus the scorer flags).
- The run directory of a development run of that configuration.

## Benchmark infrastructure shared by all methods (not part of the explainer)
List these in your report as shared:
- benchmark/bench/host.py: model loading; `get_prob` is the model's own forward.
- benchmark/bench/plan.py and benchmark/bench/targets.py: targets and the candidate set Ec with its hop table.
- benchmark/bench/replay.py and run_node.py's replay: fidelity and native replay.
- benchmark/bench/stats.py.
- The pretrained TGAT/TGN checkpoints.

The packet scorer (benchmark/bench/packets.py) is part of OUR explainer. It reads the explained model's weights and
neighbour finder, never another explainer's.

## Forbidden components
The standalone path must not import, call or copy any of these:
- QIEA-TGX(+) search code: the native/Plus sources under the assets cache (`functions/QIEA*_func.py`, `EA`), and the
  harness wrappers in benchmark/bench/baselines.py.
- benchmark/bench/screened_plus.py (phase P), and in benchmark/bench/ours.py: `_observe`, `_draw_caps`,
  `_banzhaf_prior`, `_phase_s` (phase S). These replicate QIEA-TGX's hop-aware observation, rotation and prior.
- Any other explainer's search, outputs or checkpoints: GreeDy, CoDy (cody_adapter), PGExplainer and its navigator
  checkpoints, T-GNNExplainer, TempME, GA, Random.

## The standalone module
- The method lives in benchmark/bench/standalone/ (explainer.py, README.md).
- It imports only numpy/torch, bench/packets.py (the scorer) and bench/common.py (neutral helpers: NativeEval,
  unique_rows, hop_structure, canon). bench/ours.py also uses bench/common.py.
- Benchmark glue: bench/standalone_adapter.py loads the model through the shared host and supplies the native forward.
  run_node.py selects it with `method: standalone`.
- Components of the S3 configuration (`phases: HELC, exact: 1, canon: 1, c_capswap: 1, l_capswap: 1, l_starts: 6,
  l_jaccard: 0.5`; factual adds `density_feats: 1, allow_empty: 1`):
  - exact per-context packet tables (`packets.engine_for(exact=True)`: the explained model's lower-layer attention for
    every own-event subset of every lower context; TGN per mask window), part of our scorer;
  - phase H, the 1-hop layer screen (`_phase_h`): an exhaustive enumeration of 1-hop-only sets, screened by the
    packets. Judge explicitly whether it is a generic rule from the model's computation or a copy of QIEA-TGX's
    hop-aware observation order (`_observe`);
  - phase E (packet cross-entropy search), phase L (packet local search to convergence from diverse native sets)
    and phase C (local search with at-cap block-swaps and ejections);
  - ruin-and-recreate moves (`c_lns`) exist but are off (0) in S3.

## Mechanical checks (run them yourself and include their output)
- `uv run --locked --project benchmark python benchmark/tools/independence_checks.py --out <DIR> [--cases ...]`. It
  writes static_closure.json, trace.json and report.json, and exits 0 only if everything passes. It performs:
  - **(a) Module isolation:** the static import closure of bench.standalone. List it in your report. It must contain
    no forbidden module.
  - **(b) Import guard:** a sys.meta_path finder that raises on any forbidden module, plus an audit hook that raises on
    opening explainer checkpoints or QIEA search files, while the method explains dev cases (TGAT + TGN, CF + factual).
  - **(c) Runtime trace:** a sys.setprofile trace of those cases. No forbidden module or function may be executed.
- Review the forbidden patterns in the script. Do not trust them blindly: add patterns if anything is missing.
- **Equivalence check:** the module version must give the same explanations as the S-node runs that support the lock.
  The comparison is recorded in DEV_LOG.md and in the equivalence node's run. Re-check a sample yourself.
  - S3's run, task 1: variants eq_ours_s1 / eq_mod_s1 / eq_ours_s2 / eq_mod_s2 on the first 2 dev cases of every
    cell. `tools/equivalence_check.py --run <S3 bench_out> --s1 <S1 bench_out> --s2 <S2 bench_out>` compares them
    with each other and with the S1 (a4ffa2fa) and S2 (d1756536) records.
  - S3's own dev and spent-v2 results come from the module directly (method: standalone).

## Checks
1. **Static independence.**
   - Build the import graph and the static call graph of the standalone path: `OursRunner.run_case` with the given
     kwargs, and everything it can reach for those kwargs.
   - None of the forbidden components may be reachable.
   - Note any forbidden function that is defined in the same module but unreachable for this configuration. Report
     it, but it is not a FAIL by itself.
2. **Runtime independence.**
   - Run the configuration on a few dev cases (CPU, at least one TGAT and one TGN case, CF and factual) under
     `sys.setprofile` (or an equivalent tracer).
   - Record every (module, function) executed.
   - Confirm that no forbidden module or function ran, and save the trace log.
3. **No copied algorithms.**
   - Compare the standalone search code (beam, greedy, local search, blocks, canon, and any new phase) with the
     QIEA-TGX(+) sources and the baseline sources.
   - Flag reused logic or constants: qubit amplitudes, rotation angles (0.01 pi, theta_H), ARGO step sizes, observation
     order, agent exchange, early-stop thresholds (n1/n2), post-optimisation.
   - Any reuse must be justified as a generic rule, or it fails. Example of a generic rule: "a 2-hop event only
     matters while one of its 1-hop connectors is kept", which follows from the model's computation.
4. **No borrowed information.**
   - The method may use only the explained model, the shared candidate set, the targets and its own packet scorer.
   - Check: no baseline outputs, rankings, priors or learned explainer weights; no reads of other runs' records.
5. **Shared parts documented.** List the shared infrastructure above and confirm the explainer uses nothing else.
6. **Novelty against the literature** (use the `orx-lit-review` skill).
   - Compare the design with at least: SubgraphX (arXiv 2102.05152), GStarX (2201.12380), CoDy/GreeDy (2403.16846),
     T-GNNExplainer (ICLR 2023), TempME (2310.19324), TGNNSHAP (2604.24078), MemExplainer (2607.07716), and the
     granular-ball synergy paper (2607.21381). Add any closer work you find.
   - State what overlaps and what is new, with citations.
   - You cannot prove uniqueness. Report the closest prior work and the differences.
   - FAIL if a published method is essentially the same design.

## Verdict
- **PASS:** checks 1–5 hold and no published method is essentially the same.
- **CONCERNS:** minor issues, e.g. unreachable forbidden code in the same module, or a generic rule whose
  justification is debatable.
- **FAIL:** any forbidden component is reachable or executed, any copied algorithm is not justified, any borrowed
  information is used, or an essentially identical published design exists.
