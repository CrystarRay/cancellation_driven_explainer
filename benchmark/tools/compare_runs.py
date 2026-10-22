"""Merge replayed results of several run directories and write paired per-cell comparisons.

Usage: compare_runs.py OUT_DIR --runs DIR [DIR ...] --ours NAME [NAME ...] --baselines NAME [...]
Only aggregates existing replay files (no model calls).
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench import summarize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--ours", nargs="+", required=True)
ap.add_argument("--baselines", nargs="+", required=True)
a = ap.parse_args()
out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=False)
(out / "replay").mkdir()
summarize.write(out, {"extra_replay": a.runs, "ours": a.ours, "baselines": a.baselines,
                      "variants": a.ours + a.baselines})
(out / "inputs.json").write_text(json.dumps(vars(a), indent=1))
