"""Additional post-result native verification; never changes labels/selection."""
import json
from pathlib import Path

from sampling_cliff import exact_cancellation as exact
from sampling_cliff.cancellation_prediction import read_features
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.history_prediction import _load,_probe
from sampling_cliff.model import sha256_file
from sampling_cliff.path_direction import local_changes

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/"results"
result={"scope":"Post-result native verification of the first qualified readout in each new query; no rate, path or label changes.",
        "script_sha256":sha256_file(__file__),"datasets":{}}
for dataset in ("wikipedia","reddit"):
    features,_=read_features(dataset)
    path=RESULTS/f"{dataset}_cancellation_condition_outcomes.json"
    actual=json.loads(path.read_text())
    _,_,frozen=_load(dataset)
    cases=[]
    for planned,observed in zip(features["cases"],actual["cases"]):
        qualifying=[event for event in planned["panel"] if observed["contexts"]["old"][str(event)]["physical"]["qualified"]]
        if not qualifying: continue
        event=qualifying[0]; key=str(event); probe=_probe(planned["probe"])
        baseline=capture_gate(frozen,probe,planned["windows"][0],probe.crossing_outside_time)
        delta=local_changes(frozen,baseline,[event])[event]
        paths=exact.physical_paths(baseline,event,delta)
        focal=planned["events"][key]["focal_name"]
        native={}; errors=[]
        for name,complement in (("dp",False),("dc",True)):
            partial=exact.packet_partition(delta,paths,focal,complement)
            inputs=exact.route_inputs(frozen,baseline,event,partial)
            logit=exact.native_clamped_score(frozen,probe,planned["windows"][0],probe.crossing_outside_time,baseline,event,inputs)
            native[name]=baseline["logit"]-logit
            errors.append(abs(native[name]-observed["contexts"]["old"][key]["physical"][name]))
        if max(errors)>1e-5: raise RuntimeError("Positive-example native validation failed")
        cases.append({"target_event_id":probe.target.event_id,"event_id":event,"focal_name":focal,
                      "unmasked_logit":baseline["logit"],"native_effects":native,"maximum_error":max(errors)})
    result["datasets"][dataset]={"outcomes_sha256":sha256_file(path),"cases":cases,
                                  "validated_queries":len(cases),"maximum_error":max(row["maximum_error"] for row in cases) if cases else None}
(RESULTS/"tgat_cancellation_positive_validation.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps({d:{"queries":r["validated_queries"],"maximum_error":r["maximum_error"]} for d,r in result["datasets"].items()},indent=2))
