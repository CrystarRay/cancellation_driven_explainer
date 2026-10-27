"""Module-move equivalence check (records only; no model calls).

Compares, per dev case and configuration X in {s1, s2}:
  (a) eq_ours_X (bench/ours.py OursRunner) vs eq_mod_X (bench/standalone CancellationExplainer), same run;
  (b) eq_mod_X vs the S-node run record cgs_sX (the run that supports the dev results);
  (c) eq_ours_X vs cgs_sX.
Outcome per pair: "identical" (same explanation set and |objective difference| <= tol), "tie" (different sets with
equal objective within tol: an equal-value tie-break), or "differs".

Usage: equivalence_check.py --run DIR --s1 DIR --s2 DIR [--tol 1e-6] [--out-json FILE] [--out-md FILE]
"""
import argparse, collections, json, pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--s1", required=True); ap.add_argument("--s2", required=True)
ap.add_argument("--tol", type=float, default=1e-6); ap.add_argument("--out-json"); ap.add_argument("--out-md")
a = ap.parse_args()


def load(run, variant):
    out = {}
    for p in (pathlib.Path(run) / "runs" / variant).glob("*/shard*.jsonl"):
        if "_" in p.stem.replace("shard", ""):          # dev shards only (non-dev shards are shardNNN_split)
            continue
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[(r["case_id"], r["phi"])] = r
    return out


def compare(A, B):
    rows = []
    for k in sorted(set(A) & set(B)):
        ra, rb = A[k], B[k]
        same = sorted(ra["explanation"]) == sorted(rb["explanation"])
        d = abs(ra["best_objective_logit"] - rb["best_objective_logit"])
        outcome = "identical" if same and d <= a.tol else ("tie" if d <= a.tol else "differs")
        rows.append({"case_id": k[0], "phi": k[1], "outcome": outcome, "obj_a": ra["best_objective_logit"],
                     "obj_b": rb["best_objective_logit"], "size_a": len(ra["explanation"]),
                     "size_b": len(rb["explanation"]), "forwards_a": ra["full_forward_calls"],
                     "forwards_b": rb["full_forward_calls"]})
    return rows


report, lines = {}, ["| config | pair | cases | identical | tie | differs |", "|---|---|---|---|---|---|"]
for X, srun in (("s1", a.s1), ("s2", a.s2)):
    ours, mod, rec = load(a.run, f"eq_ours_{X}"), load(a.run, f"eq_mod_{X}"), load(srun, f"cgs_{X}")
    for pair, (A, B) in {"ours.py vs module": (ours, mod), f"module vs cgs_{X} record": (mod, rec),
                         f"ours.py vs cgs_{X} record": (ours, rec)}.items():
        rows = compare(A, B)
        c = collections.Counter(r["outcome"] for r in rows)
        report[f"{X}: {pair}"] = {"counts": dict(c), "rows": rows}
        lines.append(f"| {X} | {pair} | {len(rows)} | {c['identical']} | {c['tie']} | {c['differs']} |")
        for r in rows:
            if r["outcome"] != "identical":
                lines.append(f"|  | {r['outcome']}: {r['case_id']} | | obj {r['obj_a']:+.6f} vs {r['obj_b']:+.6f} | "
                             f"size {r['size_a']} vs {r['size_b']} | fwd {r['forwards_a']} vs {r['forwards_b']} |")
md = "\n".join(lines)
print(md)
if a.out_json:
    pathlib.Path(a.out_json).write_text(json.dumps(report, indent=1), encoding="utf-8")
if a.out_md:
    pathlib.Path(a.out_md).write_text(md + "\n", encoding="utf-8")
