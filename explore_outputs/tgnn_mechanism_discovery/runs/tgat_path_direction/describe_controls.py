"""Descriptive time-control summaries; no change to locked primary tests/gates.

Added while full outcome evaluation was running, after prediction locking.
Summarizes already specified equal-amplitude controls from stored raw profiles.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261014)
    samples = rng.choice(values, (10000, len(values)))
    return {"median": float(np.median(values)),
            "median_case_bootstrap_95_interval": np.quantile(np.median(samples, 1), [.025, .975]).tolist(),
            "positive_count": int(np.sum(values > 0)), "case_count": len(values)}


result = {"scope": "Descriptive summaries of pre-specified raw time controls; not additional continuation gates.",
          "script_sha256": sha(__file__), "datasets": {}}
for dataset in ("wikipedia", "reddit"):
    ppath = RESULTS / f"{dataset}_path_direction_predictions.json"
    ypath = RESULTS / f"{dataset}_path_direction_outcomes.json"
    p, y = json.loads(ppath.read_text()), json.loads(ypath.read_text())
    rows, failures = [], []
    for planned, actual in zip(p["holdout"], y["holdout"]):
        assert planned["probe"]["target"]["event_id"] == actual["target_event_id"]
        norms = {}
        for label, start, end in (
                ("crossing", "crossing_outside", "crossing_inside"),
                ("outside_control", "outside_control", "crossing_outside"),
                ("inside_control", "crossing_inside", "inside_control")):
            residuals = []
            for event in planned["panel"]:
                key = str(event)
                full = actual["effects"][end][key] - actual["effects"][start][key]
                frozen = (planned["predictions"][end]["events"][key]["frozen"]
                          - planned["predictions"][start]["events"][key]["frozen"])
                residuals.append(full - frozen)
            norms[label] = float(np.mean(np.abs(residuals)))
        rows.append({"target_event_id": actual["target_event_id"], **norms,
                     "crossing_excess": norms["crossing"] - max(norms["outside_control"], norms["inside_control"])})
        chosen = planned["intervention"]
        if chosen is not None and chosen["predicted_flip"]:
            key = str(chosen["focal_event_id"])
            old = (actual["effects"]["crossing_inside"][key]
                   - actual["effects"]["crossing_outside"][key] - planned["cross"][key]["frozen"])
            rebound = (actual["intervention"]["effects"]["crossing_inside"]
                       - actual["intervention"]["effects"]["crossing_outside"]
                       - chosen["predictions"]["crossing_inside"]["events"][key]["frozen"]
                       + planned["predictions"]["crossing_outside"]["events"][key]["frozen"])
            if abs(old) < .01:
                reason = "original_below_tolerance"
            elif abs(rebound) < .01:
                reason = "rebound_below_tolerance"
            elif np.sign(old) != np.sign(chosen["predicted_original"]):
                reason = "original_wrong_sign"
            elif np.sign(rebound) != np.sign(chosen["predicted_rebound"]):
                reason = "rebound_wrong_sign"
            else:
                reason = "success"
            failures.append({"target_event_id": actual["target_event_id"],
                             "event_id": chosen["focal_event_id"], "category": reason,
                             "predicted_original": chosen["predicted_original"], "actual_original": old,
                             "predicted_rebound": chosen["predicted_rebound"], "actual_rebound": rebound})
    result["datasets"][dataset] = {"predictions_sha256": sha(ppath), "outcomes_sha256": sha(ypath),
                                   "cases": rows, "predicted_flip_diagnostics": failures,
                                   "flip_categories": {name: sum(row["category"] == name for row in failures)
                                                       for name in ("success", "original_below_tolerance",
                                                                    "rebound_below_tolerance", "original_wrong_sign", "rebound_wrong_sign")},
                                   "summaries": {
                                       key: describe([row[key] for row in rows])
                                       for key in ("crossing", "outside_control", "inside_control", "crossing_excess")}}
(RESULTS / "tgat_path_direction_controls.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({dataset: row["summaries"] for dataset, row in result["datasets"].items()}, indent=2))
