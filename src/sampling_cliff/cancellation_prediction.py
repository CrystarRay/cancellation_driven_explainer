"""Locked new-query replication and one fixed structural condition test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import tarfile
import time

from . import cancellation_condition as condition
from . import exact_cancellation as exact
from .gate_clock import capture_gate, plan_gate_case
from .history_prediction import _load
from .model import sha256_file
from .path_direction import top_score
from .selection import select_boundary_probes
from .tgat_why import _save


BASE,ROOT,RESULTS,RUN=exact.BASE,exact.ROOT,exact.RESULTS,exact.RUN
MODEL_PATH=RESULTS/"tgat_cancellation_condition_models.json"
LOCK_PATH=RESULTS/"tgat_cancellation_condition_lock.json"


def read_models():
    models=json.loads(MODEL_PATH.read_text())
    if models["source_sha256"]!=sha256_file(condition.__file__) or models["protocol_sha256"]!=sha256_file(exact.PROTOCOL):
        raise RuntimeError("Fitted condition source/protocol changed")
    for path,digest in models["inputs_sha256"].items():
        if sha256_file(path)!=digest:
            raise RuntimeError(f"Fitted development input changed: {path}")
    return models


def previous_contexts(paths):
    contexts,targets=set(),set()
    for path in paths:
        source=json.loads(path.read_text())
        contexts.update(source.get("excluded_contexts",[]))
        targets.update(source.get("excluded_targets",[]))
        for key in ("selected","cases","development","holdout","probes"):
            for row in source.get(key,[]):
                probe=row.get("probe",row)
                target=probe.get("target",{}).get("event_id",probe.get("target_event_id"))
                if "context_node" in probe and target is not None:
                    contexts.add(int(probe["context_node"])); targets.add(int(target))
    return contexts,targets


def prepare(dataset):
    models=read_models()
    config,data,frozen=_load(dataset)
    inputs=[*sorted(BASE.glob(f"{dataset}_*selection.json")),*sorted(RESULTS.glob(f"{dataset}_*selection.json"))]
    inputs=[path for path in inputs if "cancellation_condition" not in path.name]
    contexts,targets=previous_contexts(inputs)
    probes,manifest=select_boundary_probes(data.events,frozen.neighbor_finder,dataset=dataset,
        seed=int(config["seed"]),test_start_ratio=.85,target_count=len(data.events),k=10)
    selected=[probe for probe in probes if probe.context_node not in contexts and probe.target.event_id not in targets][:100]
    if len(selected)!=100:
        raise RuntimeError("Not enough new context-disjoint probes")
    selection_path=RESULTS/f"{dataset}_cancellation_condition_selection.json"
    output=RESULTS/f"{dataset}_cancellation_condition_features.json"
    if selection_path.exists() or output.exists():
        raise RuntimeError("Never overwrite a new-query selection/feature file")
    _save(selection_path,{"dataset":dataset,"method":manifest["method"],"seed":config["seed"],
        "probes":[probe.to_dict() for probe in selected],"excluded_contexts":sorted(contexts),"excluded_targets":sorted(targets),
        "previous_selection_hashes":{str(path.relative_to(ROOT)):sha256_file(path) for path in inputs}})
    print(json.dumps({"stage":"new_selection","dataset":dataset,"count":100,"excluded_contexts":len(contexts)}),flush=True)
    result={"dataset":dataset,"cases":[],"model_sha256":sha256_file(MODEL_PATH)}
    started=time.monotonic()
    for index,probe in enumerate(selected):
        sampler=plan_gate_case(frozen,probe)
        planned=exact.plan_case(frozen,data.events,probe,sampler["windows"],sampler["panel"])
        planned["sampler_baseline_errors"]=sampler["errors"]
        for row in planned["events"].values():
            row["predictions"]={name:condition.predict(model,row["control_features"],row["overlap"])
                                for name,model in models["models"].items()}
            row["group"]="low" if row["overlap"]<=models["thresholds"][dataset] else "high"
        result["cases"].append(planned)
        if (index+1)%10==0:
            print(json.dumps({"stage":"new_features","dataset":dataset,"completed":index+1,
                              "seconds":time.monotonic()-started}),flush=True)
    hashes=exact.source_hashes(dataset,[*inputs,selection_path,MODEL_PATH,RUN/"fresh_command.sh",
                                       RESULTS/"tgat_exact_cancellation_analysis.json"])
    result["provenance"]=hashes
    _save(output,result)
    with tarfile.open(str(output)+".sources.tar.gz","w:gz") as archive:
        for relative in hashes:
            path=ROOT/relative
            if path.suffix not in (".npy",".csv",".pth"):
                archive.add(path,arcname=relative)


def lock():
    if LOCK_PATH.exists():
        raise RuntimeError("Never overwrite a global prediction lock")
    read_models()
    record={"created_at":datetime.now(timezone.utc).isoformat(),"model_sha256":sha256_file(MODEL_PATH),
            "protocol_sha256":sha256_file(exact.PROTOCOL),"datasets":{}}
    for dataset in ("wikipedia","reddit"):
        path=RESULTS/f"{dataset}_cancellation_condition_features.json"
        source=json.loads(path.read_text())
        if len(source["cases"])!=100 or source["model_sha256"]!=record["model_sha256"]:
            raise RuntimeError("Incomplete or changed model-specific features")
        record["datasets"][dataset]={"features_sha256":sha256_file(path),"case_count":100}
    _save(LOCK_PATH,record)
    print(json.dumps(record,indent=2))


def read_features(dataset):
    locked=json.loads(LOCK_PATH.read_text())
    path=RESULTS/f"{dataset}_cancellation_condition_features.json"
    if sha256_file(path)!=locked["datasets"][dataset]["features_sha256"] or sha256_file(MODEL_PATH)!=locked["model_sha256"]:
        raise RuntimeError("New-query features/model changed after locking")
    if sha256_file(exact.PROTOCOL)!=locked["protocol_sha256"]:
        raise RuntimeError("Condition protocol changed after locking")
    read_models()
    source=json.loads(path.read_text())
    for relative,digest in source["provenance"].items():
        if sha256_file(ROOT/relative)!=digest:
            raise RuntimeError(f"New-query source/asset changed: {relative}")
    return source,sha256_file(LOCK_PATH)


def evaluate(dataset,smoke):
    features,lock_hash=read_features(dataset)
    _,_,frozen=_load(dataset)
    output=RESULTS/f"{dataset}_cancellation_condition_{'smoke2' if smoke else 'outcomes'}.json"
    if output.exists():
        raise RuntimeError("Never overwrite new-query exact outcomes")
    result={"dataset":dataset,"lock_sha256":lock_hash,"cases":[]}
    started=time.monotonic()
    for index,planned in enumerate(features["cases"][:2] if smoke else features["cases"]):
        probe=exact._probe(planned["probe"])
        prior={"full":{},"frozen":{}}
        for gate,windows in enumerate(planned["windows"]):
            baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
            key=f"g{gate}/crossing_outside"
            prior["full"][key],prior["frozen"][key]={},{}
            for event in planned["panel"]:
                removed=capture_gate(frozen,probe,windows,probe.crossing_outside_time,event)
                prior["full"][key][str(event)]=baseline["logit"]-removed["logit"]
                prior["frozen"][key][str(event)]=baseline["logit"]-top_score(frozen,baseline,event)[0]
        actual=exact.evaluate_case(frozen,planned,prior)
        actual["native_profiles"]=prior
        result["cases"].append(actual)
        if (index+1)%10==0:
            print(json.dumps({"stage":"new_outcomes","dataset":dataset,"completed":index+1,
                              "seconds":time.monotonic()-started}),flush=True)
            _save(str(output)+".progress.json",result)
    result["elapsed_seconds"]=time.monotonic()-started
    _save(output,result)


def summarize_condition(features,outcomes,models,dataset):
    rows=condition.rows_from(features,outcomes)
    baseline_errors,overlap_errors=[],[]
    group_contexts={"low":0,"high":0}
    group_rates={"low":[],"high":[]}
    for planned,case in zip(features["cases"],rows):
        local_groups={"low":[],"high":[]}
        for row in case:
            stored=planned["events"][str(row["event_id"])]
            row.update(stored["predictions"])
            local_groups[stored["group"]].append(row["label"])
        if case:
            baseline_errors.append(sum((row["baseline"]-row["label"])**2 for row in case)/len(case))
            overlap_errors.append(sum((row["with_overlap"]-row["label"])**2 for row in case)/len(case))
        for group,values in local_groups.items():
            if values:
                group_contexts[group]+=1; group_rates[group].append(sum(values)/len(values))
    improvement=exact.rate_record([a-b for a,b in zip(baseline_errors,overlap_errors)])
    auc={key:condition.clustered_auc(rows,key) for key in ("score","baseline","with_overlap")}
    coefficient=models["models"]["with_overlap"]["coefficients"][-1]
    summary=exact.summarize(features,outcomes)
    gate=bool(summary["causal_existence_gate"] and min(group_contexts.values())>=20
        and auc["score"]["auc"] is not None and auc["score"]["auc"]>=.65
        and auc["score"]["cluster_bootstrap_95_interval"][0]>.50
        and improvement["mean"] is not None and improvement["bootstrap_95_interval"][0]>0 and coefficient>0)
    return {"exact_cancellation":summary,"condition_gate":gate,"group_contexts":group_contexts,
            "group_query_weighted_rates":{key:exact.rate_record(value) for key,value in group_rates.items()},
            "auc":auc,"baseline_brier":exact.rate_record(baseline_errors),"with_overlap_brier":exact.rate_record(overlap_errors),
            "brier_improvement":improvement,"fitted_overlap_coefficient":coefficient,
            "threshold":models["thresholds"][dataset]}


def analyze():
    models=read_models()
    result={"model_sha256":sha256_file(MODEL_PATH),"datasets":{}}
    for dataset in ("wikipedia","reddit"):
        features,_=read_features(dataset)
        path=RESULTS/f"{dataset}_cancellation_condition_outcomes.json"
        actual=json.loads(path.read_text())
        smoke=json.loads((RESULTS/f"{dataset}_cancellation_condition_smoke2.json").read_text())
        if smoke["cases"]!=actual["cases"][:2]:
            raise RuntimeError("New-query smoke/full repeat failed")
        row=summarize_condition(features,actual,models,dataset)
        row.update({"outcomes_sha256":sha256_file(path),"smoke_exact_repeat":True})
        result["datasets"][dataset]=row
    result["replicated_causal_existence"]=all(row["exact_cancellation"]["causal_existence_gate"] for row in result["datasets"].values())
    result["replicated_prevalence"]=all(row["exact_cancellation"]["prevalence_gate"] for row in result["datasets"].values())
    result["replicated_modulation"]=all(row["exact_cancellation"]["modulation_gate"] for row in result["datasets"].values())
    result["replicated_condition"]=all(row["condition_gate"] for row in result["datasets"].values())
    _save(RESULTS/"tgat_cancellation_condition_analysis.json",result)
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","lock","evaluate","analyze"))
    parser.add_argument("--dataset",choices=("wikipedia","reddit"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.stage=="prepare": prepare(args.dataset)
    elif args.stage=="lock": lock()
    elif args.stage=="evaluate": evaluate(args.dataset,args.smoke)
    else: analyze()


if __name__=="__main__": main()
