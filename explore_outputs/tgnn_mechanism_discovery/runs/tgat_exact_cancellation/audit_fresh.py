"""Independent new-query lock, structural, route and prediction-metric audit."""
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/"explore_outputs/tgnn_mechanism_discovery"
RESULTS=BASE/"results"
SEED=20261015


def read(name): return json.loads((RESULTS/name).read_text())


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def close(a,b): np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)


def rate(values):
    if not values: return {"mean":None,"bootstrap_95_interval":None,"context_count":0}
    rng=np.random.default_rng(SEED)
    boot=rng.choice(values,(10000,len(values))).mean(1)
    return {"mean":float(np.mean(values)),"bootstrap_95_interval":np.quantile(boot,[.025,.975]).tolist(),"context_count":len(values)}


def auc(y,p):
    positive=y.astype(bool)
    n=int(positive.sum()); m=len(y)-n
    if not n or not m: return None
    return float((rankdata(p)[positive].sum()-n*(n+1)/2)/(n*m))


def cluster_auc(cases,key):
    labels=[np.array([row["label"] for row in rows],dtype=bool) for rows in cases]
    scores=[np.array([row[key] for row in rows]) for rows in cases]
    y,p=np.concatenate(labels),np.concatenate(scores)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(cases),(10000,len(cases)))
    values=[]
    for indices in draws:
        value=auc(np.concatenate([labels[i] for i in indices]),np.concatenate([scores[i] for i in indices]))
        if value is not None: values.append(value)
    return {"auc":auc(y,p),"cluster_bootstrap_95_interval":np.quantile(values,[.025,.975]).tolist() if values else None,
            "positive_events":int(y.sum()),"negative_events":int((~y).sum())}


def cancellation(record,eligible):
    d0,dp,dc,da=(record[key] for key in ("d0","dp","dc","da"))
    ep,ec,ea=dp-d0,dc-d0,da-d0
    rg=max(abs(ep),abs(ec))-abs(ea); tg=max(abs(dp),abs(dc))-abs(da)
    for key,value in (("ep",ep),("ec",ec),("ea",ea),("recursive_gain",rg),("total_gain",tg),
                      ("interaction",ea-ep-ec),("interaction_budget_ratio",abs(ea-ep-ec)/max(abs(ep)+abs(ec),1e-12))): close(record[key],value)
    qualified=bool(eligible and ep*ec<0 and min(abs(ep),abs(ec))>=.01 and rg>=.01 and tg>=.01)
    assert record["qualified"]==qualified and record["eligible"]==eligible
    assert record["opposed_meaningful"]==(ep*ec<0 and min(abs(ep),abs(ec))>=.01)
    assert record["approximately_additive"]==(abs(ea-ep-ec)<=.25*(abs(ep)+abs(ec)))
    return qualified


locked_path=RESULTS/"tgat_cancellation_condition_lock.json"
locked=read(locked_path.name)
models=read("tgat_cancellation_condition_models.json")
analysis=read("tgat_cancellation_condition_analysis.json")
assert sha(BASE/"PREREG_TGAT_EXACT_CANCELLATION.md")==locked["protocol_sha256"]==models["protocol_sha256"]
assert sha(RESULTS/"tgat_cancellation_condition_models.json")==locked["model_sha256"]==analysis["model_sha256"]
assert sha(ROOT/"src/sampling_cliff/cancellation_condition.py")==models["source_sha256"]
for name,digest in models["inputs_sha256"].items(): assert sha(name)==digest

# Recompute the prescribed fixed2000-step development diagnostics independently.
train_x,train_y,train_weights=[],[],[]
for dataset in ("wikipedia","reddit"):
    plans=read(f"{dataset}_exact_cancellation_plans.json")
    actual=read(f"{dataset}_exact_cancellation_outcomes.json")
    for p,y in zip(plans["cases"],actual["cases"]):
        eligible=[event for event in p["panel"] if p["events"][str(event)]["eligible"]]
        for event in eligible:
            f=p["events"][str(event)]
            train_x.append(f["control_features"]+[f["overlap"]])
            train_y.append(y["contexts"]["old"][str(event)]["physical"]["qualified"])
            train_weights.append(1/len(eligible))
xx=np.array(train_x); yy=np.array(train_y,dtype=float); ww=np.array(train_weights); ww/=ww.sum()
for name,width in (("baseline",4),("with_overlap",5)):
    x=xx[:,:width]; mean=np.sum(x*ww[:,None],0)
    scale=np.sqrt(np.sum((x-mean)**2*ww[:,None],0)); scale[scale<1e-12]=1
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale]); beta=np.zeros(width+1)
    for _ in range(2000):
        prob=1/(1+np.exp(-np.clip(z@beta,-35,35)))
        gradient=np.sum(z*(ww*(prob-yy))[:,None],0)
        gradient[1:]+=.01*beta[1:]
        beta-=.1*gradient
    model=models["models"][name]
    close(model["mean"],mean); close(model["scale"],scale)
    close(model["intercept"],beta[0]); close(model["coefficients"],beta[1:])

audit={"script_sha256":sha(__file__),"datasets":{}}
for dataset in ("wikipedia","reddit"):
    features_path=RESULTS/f"{dataset}_cancellation_condition_features.json"
    outcome_path=RESULTS/f"{dataset}_cancellation_condition_outcomes.json"
    smoke_path=RESULTS/f"{dataset}_cancellation_condition_smoke2.json"
    features,actual,smoke=read(features_path.name),read(outcome_path.name),read(smoke_path.name)
    selection=read(f"{dataset}_cancellation_condition_selection.json")
    assert sha(features_path)==locked["datasets"][dataset]["features_sha256"]
    assert features_path.stat().st_mtime_ns<locked_path.stat().st_mtime_ns<smoke_path.stat().st_mtime_ns<outcome_path.stat().st_mtime_ns
    assert actual["lock_sha256"]==smoke["lock_sha256"]==sha(locked_path)
    assert smoke["cases"]==actual["cases"][:2]
    for name,digest in features["provenance"].items(): assert sha(ROOT/name)==digest,name
    count=0
    with tarfile.open(str(features_path)+".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==features["provenance"][member.name]
                count+=1
    assert [row["probe"] for row in features["cases"]]==selection["probes"]
    contexts={row["context_node"] for row in selection["probes"]}
    targets={row["target"]["event_id"] for row in selection["probes"]}
    assert len(contexts)==len(targets)==len(actual["cases"])==100
    assert not contexts&set(selection["excluded_contexts"])
    assert not targets&set(selection["excluded_targets"])
    for relative,digest in selection["previous_selection_hashes"].items():
        assert sha(ROOT/relative)==digest
        prior=json.loads((ROOT/relative).read_text())
        assert not contexts&set(prior.get("excluded_contexts",[]))
        assert not targets&set(prior.get("excluded_targets",[]))
        for kind in ("selected","cases","development","holdout","probes"):
            for entry in prior.get(kind,[]):
                probe=entry.get("probe",entry)
                if "context_node" in probe: assert probe["context_node"] not in contexts
                event=probe.get("target",{}).get("event_id",probe.get("target_event_id"))
                if event is not None: assert event not in targets
    stored=analysis["datasets"][dataset]
    assert stored["outcomes_sha256"]==sha(outcome_path)
    rows=[]; rates=[]; qualifying_contexts=0; eligible_events=0; qualified_events=0
    modulation=0; brier_base=[]; brier_full=[]; groups={"low":[],"high":[]}
    for p,y in zip(features["cases"],actual["cases"]):
        assert p["probe"]["target"]["event_id"]==y["target_event_id"]
        retained=(set(np.asarray(p["windows"][0]).ravel())&set(np.asarray(p["windows"][1]).ravel()))-{
            0,p["probe"]["retimed_event_id"],p["probe"]["displaced_event_id"]}
        case=[]; success=0; changed=False; local_group={"low":[],"high":[]}
        for event in p["panel"]:
            key=str(event); f=p["events"][key]
            stable=[path for path in f["paths"] if path["group"]%2==0 or path["root_event_id"] in retained]
            focal=min(stable,key=lambda path:(-path["delta_norm"],path["group"],path["row"])) if stable else None
            assert f["focal_name"]==(focal["name"] if focal else None)
            a=set(focal["ids"])-{event} if focal else set(); sims=[]
            if focal:
                for path in f["paths"]:
                    if path["name"]==focal["name"]: continue
                    b=set(path["ids"])-{event}; sims.append(len(a&b)/len(a|b) if a|b else 0.)
            close(f["overlap"],np.mean(sims) if sims else 0.)
            assert f["eligible"]==(len(f["paths"])>=2 and focal is not None)
            expected_group="low" if f["overlap"]<=models["thresholds"][dataset] else "high"
            assert f["group"]==expected_group
            for name,model in models["models"].items():
                values=np.array(f["control_features"]+([f["overlap"]] if name=="with_overlap" else []))
                logit=model["intercept"]+np.dot((values-np.array(model["mean"]))/model["scale"],model["coefficients"])
                close(f["predictions"][name],1/(1+math.exp(-min(max(float(logit),-35),35))))
            for context in ("old","new"):
                row=y["contexts"][context][key]; effects=row["projection_effects"]
                paths=f["paths"] if context=="old" else f["new_paths"]
                eligible=len(paths)>=2 and any(path["name"]==f["focal_name"] for path in paths)
                cancellation(row["physical"],eligible)
                close(row["physical"]["d0"],effects["0"]); close(row["physical"]["da"],effects["7"])
                for name,bits in (("root_vs_neighbors",1),("key_vs_rest",2),("value_vs_rest",4)):
                    part=row["projection_partitions"][name]
                    cancellation(part,True)
                    close(part["dp"],effects[str(bits)]); close(part["dc"],effects[str(7-bits)])
                native_key=f"g{0 if context=='old' else 1}/crossing_outside"
                assert abs(effects["7"]-y["native_profiles"]["full"][native_key][key])<=1e-5
                assert abs(effects["0"]-y["native_profiles"]["frozen"][native_key][key])<=1e-5
            pa=y["contexts"]["old"][key]["physical"]; pb=y["contexts"]["new"][key]["physical"]
            changed|=pa["qualified"]!=pb["qualified"] and abs(pa["recursive_gain"]-pb["recursive_gain"])>=.01
            if f["eligible"]:
                row={"label":pa["qualified"],"score":f["overlap"],**f["predictions"]}
                case.append(row); success+=int(pa["qualified"]); local_group[f["group"]].append(pa["qualified"])
        rows.append(case); modulation+=int(changed)
        if case:
            rates.append(success/len(case)); qualifying_contexts+=int(success>0)
            eligible_events+=len(case); qualified_events+=success
            brier_base.append(np.mean([(row["baseline"]-row["label"])**2 for row in case]))
            brier_full.append(np.mean([(row["with_overlap"]-row["label"])**2 for row in case]))
        for group,values in local_group.items():
            if values: groups[group].append(sum(values)/len(values))
        for name,error in y["maximum_errors"].items(): assert error<=(1e-6 if name=="unmasked_identity" else 1e-5)
    s=stored["exact_cancellation"]
    assert (s["eligible_events"],s["qualified_events"],s["qualified_contexts"],s["modulation_contexts"])==(
        eligible_events,qualified_events,qualifying_contexts,modulation)
    assert s["eligible_query_weighted_rate"]==rate(rates)
    assert s["causal_existence_gate"]==(qualifying_contexts>=10)
    assert s["modulation_gate"]==(modulation>=10)
    assert s["prevalence_gate"]==(qualifying_contexts>=30 and bool(rates) and np.mean(rates)>=.20 and rate(rates)["bootstrap_95_interval"][0]>.10)
    for name,key in (("baseline_brier",brier_base),("with_overlap_brier",brier_full),
                     ("brier_improvement",[a-b for a,b in zip(brier_base,brier_full)])):
        derived=rate(key)
        close(stored[name]["mean"],derived["mean"]); close(stored[name]["bootstrap_95_interval"],derived["bootstrap_95_interval"])
    for group,values in groups.items():
        assert stored["group_contexts"][group]==len(values)
        assert stored["group_query_weighted_rates"][group]==rate(values)
    for key in ("score","baseline","with_overlap"):
        derived=cluster_auc(rows,key)
        for name,value in derived.items():
            if value is None: assert stored["auc"][key][name] is None
            else: close(stored["auc"][key][name],value)
    coefficient=models["models"]["with_overlap"]["coefficients"][-1]
    score=stored["auc"]["score"]
    passed=(qualifying_contexts>=10 and min(map(len,groups.values()))>=20 and score["auc"] is not None
        and score["auc"]>=.65 and score["cluster_bootstrap_95_interval"][0]>.50
        and stored["brier_improvement"]["bootstrap_95_interval"][0]>0 and coefficient>0)
    assert stored["condition_gate"]==passed
    audit["datasets"][dataset]={"new_contexts":100,"no_old_context_or_target_overlap":True,"source_archive_files":count,
        "smoke_exact_repeat":True,"global_predictions_before_labels":True,"qualified_contexts":qualifying_contexts,
        "physical_cancellation_events":qualified_events,"causal_existence_gate":qualifying_contexts>=10,
        "modulation_gate":modulation>=10,"condition_gate":bool(passed)}
assert analysis["replicated_causal_existence"]==all(row["causal_existence_gate"] for row in audit["datasets"].values())
assert analysis["replicated_modulation"]==all(row["modulation_gate"] for row in audit["datasets"].values())
assert analysis["replicated_condition"]==all(row["condition_gate"] for row in audit["datasets"].values())
audit["status"]="PASS"
text=json.dumps(audit,indent=2,sort_keys=True)
(RESULTS/"tgat_cancellation_condition_audit.json").write_text(text+"\n")
Path(__file__).with_name("audit_fresh_output.json").write_text(text+"\n")
print(text)
