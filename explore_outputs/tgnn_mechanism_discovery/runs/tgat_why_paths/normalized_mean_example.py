"""Analytic sanity example: constant baseline weights still allow recomposition."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
values = {"A": 0.0, "B": 2.0, "C": 0.0, "X": 6.0}
fixed_times = {"A": 1.0, "B": 2.0, "C": 3.0}
conditions = {"outside_control": 0.8125, "outside": 0.9375,
              "inside": 1.0625, "inside_control": 1.1875}
assert np.array_equal(np.diff(list(conditions.values())), [0.125] * 3)
records = {}
for name, candidate_time in conditions.items():
    times = {**fixed_times, "X": candidate_time}
    panel = sorted(times, key=times.get)[-3:]
    logit = float(np.mean([values[key] for key in panel]))
    effects = {key: logit - float(np.mean([values[event] for event in panel if event != key]))
               for key in ("B", "C")}
    fixed_denominator_effects = {key: values[key] / 3 for key in ("B", "C")}
    records[name] = {"sampled_events": panel, "logit": logit,
                     "baseline_B_weight": 1 / 3,
                     "no_backfill_renormalized_effects": effects,
                     "fixed_denominator_value_zeroing_effects": fixed_denominator_effects}


def distance(left, right):
    a = np.array([records[left]["no_backfill_renormalized_effects"][key] for key in ("B", "C")])
    b = np.array([records[right]["no_backfill_renormalized_effects"][key] for key in ("B", "C")])
    return float(np.abs(a - b).sum() / (np.abs(a).sum() + np.abs(b).sum()))


excess = distance("outside", "inside") - max(distance("outside_control", "outside"),
                                               distance("inside", "inside_control"))
assert abs(excess - 0.75) < 1e-12
assert records["outside"]["fixed_denominator_value_zeroing_effects"] == records["inside"]["fixed_denominator_value_zeroing_effects"]
result = {"status": "analytic_sanity_example_not_fitted_TGAT_evidence",
          "description": "Recent-3 uniform mean; mask-after-sampling renormalizes the two remaining weights.",
          "scope": "A possible generic calculation, not a proof that it dominates actual TGAT.",
          "conditions": records, "retained_profile_excess": excess,
          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
path = ROOT / "explore_outputs/tgnn_mechanism_discovery/results/normalized_mean_boundary_example.json"
path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
