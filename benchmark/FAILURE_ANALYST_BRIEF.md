# Failure-analyst brief (development cases only)

You examine ONLY development cases (plan cases with split == "dev"; never "heldout"). Do not modify
repository files and do not run heavy compute (no more than one small Python process at a time,
CPU only, a few minutes at most; the machine crashes under memory pressure).

Inputs (read-only):
- Frozen plans: benchmark/plans/*.json (candidates, hop tables, caps per case).
- Baseline records: <ROOT_RUN>/runs/<method>/<setting>__<kind>__phi<phi>/shard*.jsonl and replayed
  fidelities <ROOT_RUN>/replay/*.jsonl (variants incl. greedy_floor, pg_floor, tgnnex_best).
- Our records: <OURS_RUNS>/runs/<variant>/.../shard*.jsonl (fields: kept, explanation_size, cap,
  best_found_at_eval, phase_calls, surrogate_spearman_on_evaluated, surrogate_mae_on_evaluated,
  n_masked_events, n_masked_in_explanation, seconds) and <OURS_RUNS>/replay/*.jsonl.
- Code: benchmark/bench/ours.py, packets.py, screened_plus.py.

Task: for every cell where our best variant loses to the best protocol-compliant baseline on dev,
list the losing cases and sort them into causes, with evidence per case:
(a) scorer ranked sets wrongly (the baseline's set is predicted worse than ours by the packet
    surrogate although natively better) - you may score the baseline's set with the surrogate in ONE
    small CPU process if needed;
(b) the better set was never proposed (surrogate prefers it, but it was not evaluated);
(c) TGN-specific problem; (d) budget ran out (best found at the last evaluations, still improving);
(e) explanation smaller than the cap although filling the cap helps; (f) other.
Then return AT MOST 5 ranked proposals (rationale, how cancellation stays central, which cells,
cost, matched ablation). Keep under 900 words.
