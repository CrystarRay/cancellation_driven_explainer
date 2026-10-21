"""Development comparison of our variants vs baselines from replayed fidelities (no model calls).

Usage: dev_report.py --baseline-run DIR --ours-runs DIR [DIR ...] [--split dev] [--out FILE]
Best baseline per cell = highest mean among protocol-compliant full-coverage baselines on the
cases shared by our variant and every such baseline (a harness error on one case drops that case
for all methods; reported as "dropped"). T-GNNExplainer, limited to 10 dev cases/cell, is
reported separately.
"""
import argparse
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402

FULL = ["qiea_native", "qiea", "qiea_plus", "ga", "greedy_floor", "random", "pg_floor", "cody"]
EXTRA = ["tgnnex", "tgnnex_best", "greedy", "pg"]

ap = argparse.ArgumentParser()
ap.add_argument("--baseline-run", required=True)
ap.add_argument("--ours-runs", nargs="+", required=True)
ap.add_argument("--split", default="dev")
ap.add_argument("--out")
a = ap.parse_args()


def load(d):
    rows = []
    for p in sorted((pathlib.Path(d) / "replay").glob("*.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


data = collections.defaultdict(lambda: collections.defaultdict(dict))
meta = collections.defaultdict(lambda: collections.defaultdict(dict))
for d in [a.baseline_run] + a.ours_runs:
    for r in load(d):
        if r["split"] != a.split:
            continue
        key = (r["setting"], r["kind"], r["phi"])
        data[key][r["variant"]][r["case_id"]] = r["fidelity"]
        meta[key][r["variant"]][r["case_id"]] = r
ours_names = sorted({v for d in a.ours_runs for r in load(d) for v in [r["variant"]]})
lines = []
for key in sorted(data):
    by = data[key]
    for o in [n for n in ours_names if n in by]:
        present = [b for b in FULL if b in by]
        if not present:
            continue
        ids = sorted(set(by[o]).intersection(*[set(by[b]) for b in present]))
        dropped = len(by[o]) - len(ids)
        means = {b: np.mean([by[b][i] for i in ids]) for b in present}
        best = max(means, key=means.get)
        ov = np.array([by[o][i] for i in ids])
        sec = np.mean([meta[key][o][i]["seconds"] or 0 for i in ids])
        fwd = max(meta[key][o][i]["full_forward_calls"] or 0 for i in ids)
        s = stats.paired(ov, [by[best][i] for i in ids])
        line = (f"{key[0]:11s} {key[1]:14s} phi={key[2]} n={len(ids):3d} | {o:18s} {ov.mean():.4f}+-{ov.std(ddof=1):.4f} "
                f"| best={best} {means[best]:.4f} d={s['mean_diff']:+.4f} CI[{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}] "
                f"W/T/L {s['win']}/{s['tie']}/{s['loss']} | fwd<= {fwd} sec {sec:.1f}"
                + (f" | dropped {dropped}" if dropped else ""))
        abl = o + "_additive" if not o.endswith("_additive") else None
        if abl and abl in by and set(ids) <= set(by[abl]):
            sa = stats.paired(ov, [by[abl][i] for i in ids])
            line += f" | vs ablation d={sa['mean_diff']:+.4f} CI[{sa['ci95'][0]:+.4f},{sa['ci95'][1]:+.4f}] W/T/L {sa['win']}/{sa['tie']}/{sa['loss']}"
        tg = [i for i in ids if i in by.get("tgnnex_best", {})]
        if tg:
            line += f" | tgnnex_best[{len(tg)}] {np.mean([by['tgnnex_best'][i] for i in tg]):.4f} vs ours {np.mean([by[o][i] for i in tg]):.4f}"
        if not o.endswith("_additive"):
            lines.append(line)
text = "\n".join(lines)
print(text)
if a.out:
    pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
