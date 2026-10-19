"""Serialize frozen scalar summaries, accepting NumPy scalar return values."""
import json
from pathlib import Path

import numpy as np

from sampling_cliff.gate_clock import read_plan, summarize_dataset
from sampling_cliff.model import sha256_file
from sampling_cliff import reversal_oracle

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"


def encode(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


result = {"datasets":{}}
for dataset in ("wikipedia","reddit"):
    plans,_ = read_plan(dataset,"gate_clock")
    path = RESULTS/f"{dataset}_gate_clock_outcomes.json"
    actual = json.loads(path.read_text())
    smoke = json.loads((RESULTS/f"{dataset}_gate_clock_smoke2.json").read_text())
    assert smoke["cases"]==actual["cases"][:2]
    row = summarize_dataset(plans,actual)
    row.update({"outcomes_sha256":sha256_file(path),"smoke_exact_repeat":True})
    result["datasets"][dataset] = row
result["replicated_strong_interaction"] = all(row["strong_interaction_gate"] for row in result["datasets"].values())
coverage = all(min(row["fanout_split_low_count"],row["fanout_split_high_count"])>=20 for row in result["datasets"].values())
result["stage_C_eligible"] = result["replicated_strong_interaction"] and coverage
result["stage_C_decision"] = ("PROCEED_FIXED_FANOUT" if result["stage_C_eligible"] else
    "SKIP_STRONG_INTERACTION_GATE_FAILED" if not result["replicated_strong_interaction"] else
    "SKIP_FIXED_PROPERTY_INSUFFICIENT_VARIATION")
result["analysis_script_sha256"] = sha256_file(Path(__file__))
(RESULTS/"tgat_gate_clock_analysis.json").write_text(json.dumps(result,indent=2,sort_keys=True,default=encode)+"\n")
print(json.dumps({key:result[key] for key in ("replicated_strong_interaction","stage_C_eligible","stage_C_decision")}))
reversal_oracle.analyze()
