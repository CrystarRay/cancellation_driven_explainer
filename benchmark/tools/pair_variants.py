"""Paired comparison of two variants (possibly from different runs) per cell, from replay files.

Usage: pair_variants.py --runs DIR [DIR ...] --a NAME --b NAME [--split dev]
"""
import argparse
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from bench import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--split", default="dev")
a = ap.parse_args()
data = collections.defaultdict(lambda: collections.defaultdict(dict))
for d in a.runs:
    for p in sorted((pathlib.Path(d) / "replay").glob("*.jsonl")):
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["split"] == a.split:
                    data[(r["setting"], r["kind"], r["phi"])][r["variant"]][r["case_id"]] = r["fidelity"]
diffs = []
for key in sorted(data):
    by = data[key]
    if a.a not in by or a.b not in by:
        continue
    ids = sorted(set(by[a.a]) & set(by[a.b]))
    x, y = np.array([by[a.a][i] for i in ids]), np.array([by[a.b][i] for i in ids])
    s = stats.paired(x, y)
    diffs.append(s["mean_diff"])
    print(f"{key[0]:11s} {key[1]:14s} phi={key[2]} n={len(ids):3d} {a.a} {x.mean():.5f} vs {a.b} {y.mean():.5f} "
          f"d={s['mean_diff']:+.5f} CI[{s['ci95'][0]:+.5f},{s['ci95'][1]:+.5f}] W/T/L {s['win']}/{s['tie']}/{s['loss']}")
if diffs:
    print(f"mean of per-cell differences over {len(diffs)} cells: {np.mean(diffs):+.5f}")
