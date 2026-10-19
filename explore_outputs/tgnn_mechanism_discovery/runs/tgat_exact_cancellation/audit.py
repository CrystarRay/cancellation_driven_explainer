"""Independent structural, exact-effect, clustered-rate and provenance audit."""
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
import yaml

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


def check_record(record,d0,dp,dc,da,eligible):
    ep,ec,ea=dp-d0,dc-d0,da-d0
    rg=max(abs(ep),abs(ec))-abs(ea)
    tg=max(abs(dp),abs(dc))-abs(da)
    j=ea-ep-ec
    opposed=ep*ec<0 and min(abs(ep),abs(ec))>=.01
    qualified=eligible and opposed and rg>=.01 and tg>=.01
    for key,value in (("d0",d0),("dp",dp),("dc",dc),("da",da),("ep",ep),("ec",ec),("ea",ea),
                      ("recursive_gain",rg),("total_gain",tg),("interaction",j),
                      ("interaction_budget_ratio",abs(j)/max(abs(ep)+abs(ec),1e-12))): close(record[key],value)
    assert record["opposed_meaningful"]==opposed
    assert record["qualified"]==qualified
    assert record["eligible"]==eligible
    assert record["approximately_additive"]==(abs(j)<=.25*(abs(ep)+abs(ec)))
    return bool(qualified)


analysis=read("tgat_exact_cancellation_analysis.json")
audit={"script_sha256":sha(__file__),"datasets":{}}
for dataset in ("wikipedia","reddit"):
    plans_path=RESULTS/f"{dataset}_exact_cancellation_plans.json"
    lock_path=RESULTS/f"{dataset}_exact_cancellation_lock.json"
    outcome_path=RESULTS/f"{dataset}_exact_cancellation_outcomes.json"
    smoke_path=RESULTS/f"{dataset}_exact_cancellation_smoke2.json"
    p,y,lock,smoke=read(plans_path.name),read(outcome_path.name),read(lock_path.name),read(smoke_path.name)
    assert lock["plans_sha256"]==sha(plans_path)
    assert lock["protocol_sha256"]==sha(BASE/"PREREG_TGAT_EXACT_CANCELLATION.md")
    for relative,digest in p["provenance"].items(): assert sha(ROOT/relative)==digest,relative
    archive_count=0
    with tarfile.open(str(plans_path)+".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==p["provenance"][member.name]
                archive_count+=1
    assert plans_path.stat().st_mtime_ns<lock_path.stat().st_mtime_ns<smoke_path.stat().st_mtime_ns<outcome_path.stat().st_mtime_ns
    assert smoke["cases"]==y["cases"][:2]
    assert smoke["lock_sha256"]==y["lock_sha256"]==sha(lock_path)
    prior_plans=read(f"{dataset}_gate_clock_plans.json")["cases"]
    prior_outcomes=read(f"{dataset}_gate_clock_outcomes.json")["cases"]
    stored=analysis["datasets"][dataset]
    assert stored["outcomes_sha256"]==sha(outcome_path)
    assert len(p["cases"])==len(y["cases"])==100
    cfg=yaml.safe_load((ROOT/f"configs/{dataset}_full_panel.yaml").read_text())
    events=pd.read_csv(ROOT/cfg["paths"]["events"],usecols=["u","i","ts","idx"])
    by_id=events.set_index("idx")
    readout_ids={event for case in p["cases"] for event in case["panel"]}
    pairs={(int(by_id.loc[event,"u"]),int(by_id.loc[event,"i"])) for event in readout_ids}
    subset=events.loc[pd.MultiIndex.from_frame(events[["u","i"]]).isin(pairs)]
    times={key:np.sort(group.ts.to_numpy()) for key,group in subset.groupby(["u","i"],sort=False)}
    rates=[]
    eligible_count,qualified_count,success_contexts,modulation=0,0,0,0
    releases,onsets,approx,projections,single_qualified,single_total=0,0,0,0,0,0
    overlaps=[]
    for planned,actual,prior,previous in zip(p["cases"],y["cases"],prior_plans,prior_outcomes):
        assert planned["probe"]==prior["probe"] and planned["windows"]==prior["windows"]
        assert planned["panel"]==prior["panel"] and planned["diagnostic_ids"]==planned["panel"][:3]
        target=planned["probe"]["target"]["event_id"]
        assert target==actual["target_event_id"]==previous["target_event_id"]
        retained=(set(np.asarray(planned["windows"][0]).ravel())&set(np.asarray(planned["windows"][1]).ravel()))-{
            0,planned["probe"]["retimed_event_id"],planned["probe"]["displaced_event_id"]}
        for error in planned["errors"].values(): assert error<=1e-6
        local_eligible,local_success,changed=0,0,False
        for event in planned["panel"]:
            key=str(event); features=planned["events"][key]
            paths=features["paths"]
            old_names=[]
            for context,recorded in (("old",paths),("new",features["new_paths"])):
                gate=0 if context=="old" else 1
                condition=f"g{gate}/crossing_outside"
                expected=[]
                for group_index,ids in enumerate(prior["lower_ids"][condition]):
                    for row,packet in enumerate(ids):
                        if event not in packet: continue
                        is_root=group_index%2==0
                        root_event=0 if is_root else prior["root_ids"][condition][group_index//2][row]
                        if not is_root and root_event in (0,event): continue
                        name=f"{group_index//2}/root" if is_root else f"{group_index//2}/event:{root_event}"
                        expected.append((name,group_index,row,root_event,[x for x in packet if x]))
                assert [(v["name"],v["group"],v["row"],v["root_event_id"],v["ids"]) for v in recorded]==expected
            stable=[path for path in paths if path["group"]%2==0 or path["root_event_id"] in retained]
            focal=min(stable,key=lambda path:(-path["delta_norm"],path["group"],path["row"])) if stable else None
            assert features["focal_name"]==(focal["name"] if focal else None)
            assert features["path_count"]==len(paths)
            assert features["eligible"]==(len(paths)>=2 and focal is not None)
            a=set(focal["ids"])-{event} if focal else set()
            similarities=[]
            if focal:
                for other in paths:
                    if other["name"]==focal["name"]: continue
                    b=set(other["ids"])-{event}
                    similarities.append(len(a&b)/len(a|b) if a|b else 0.)
            score=float(np.mean(similarities)) if similarities else 0.
            close(features["overlap"],score)
            pair=(int(by_id.loc[event,"u"]),int(by_id.loc[event,"i"]))
            frequency=int(np.searchsorted(times[pair],planned["probe"]["target"]["timestamp"],side="left"))
            assert features["pair_frequency"]==frequency
            focal_name=focal["name"] if focal else None
            dpnorm=focal["delta_norm"] if focal else 0.
            pbase=focal["baseline_norm"] if focal else 0.
            other_norm=math.sqrt(sum(path["delta_norm"]**2 for path in paths if path["name"]!=focal_name))
            other_base=math.sqrt(sum(path["baseline_norm"]**2 for path in paths if path["name"]!=focal_name))
            close(features["control_features"],[math.log1p(len(paths)),math.log1p(frequency),
                math.log1p(dpnorm/max(pbase,1e-12)),math.log1p(other_norm/max(other_base,1e-12))])
            for context in ("old","new"):
                row=actual["contexts"][context][key]
                effects=row["projection_effects"]
                assert set(effects)==set(map(str,range(8)))
                context_paths=paths if context=="old" else features["new_paths"]
                assert row["path_count"]==len(context_paths) and row["focal_name"]==focal_name
                eligible=len(context_paths)>=2 and any(path["name"]==focal_name for path in context_paths)
                check_record(row["physical"],effects["0"],row["physical"]["dp"],row["physical"]["dc"],effects["7"],eligible)
                for name,bits in (("root_vs_neighbors",1),("key_vs_rest",2),("value_vs_rest",4)):
                    check_record(row["projection_partitions"][name],effects["0"],effects[str(bits)],effects[str(7-bits)],effects["7"],True)
                prior_key=f"g{0 if context=='old' else 1}/crossing_outside"
                assert abs(effects["0"]-previous["frozen"][prior_key][key])<=1e-5
                assert abs(effects["7"]-previous["full"][prior_key][key])<=1e-5
            old=actual["contexts"]["old"][key]; new=actual["contexts"]["new"][key]
            pa,pb=old["physical"],new["physical"]
            proj=any(row["qualified"] for row in old["projection_partitions"].values())
            projections+=int(proj)
            if old["path_count"]==1:
                single_total+=1; single_qualified+=int(proj)
            if features["eligible"]:
                local_eligible+=1; local_success+=int(pa["qualified"])
                approx+=int(pa["qualified"] and pa["approximately_additive"])
                overlaps.append((score,target))
            transition=pa["qualified"]!=pb["qualified"] and abs(pa["recursive_gain"]-pb["recursive_gain"])>=.01
            changed|=transition
            releases+=int(transition and pa["qualified"]); onsets+=int(transition and pb["qualified"])
        if local_eligible: rates.append(local_success/local_eligible)
        eligible_count+=local_eligible; qualified_count+=local_success
        success_contexts+=int(local_success>0); modulation+=int(changed)
        for name,error in actual["maximum_errors"].items(): assert error<=(1e-6 if name=="unmasked_identity" else 1e-5)
    for name,value in (("eligible_events",eligible_count),("qualified_events",qualified_count),("eligible_contexts",len(rates)),
                       ("qualified_contexts",success_contexts),("modulation_contexts",modulation),("released_event_contexts",releases),
                       ("onset_event_contexts",onsets),("qualified_approximately_additive_events",approx),("projection_qualified_events",projections)):
        assert stored[name]==value,(dataset,name,stored[name],value)
    assert stored["single_physical_path_projection_cancellation"]=={"qualified":single_qualified,"events":single_total}
    if rates:
        rng=np.random.default_rng(SEED)
        ci=np.quantile(rng.choice(rates,(10000,len(rates))).mean(1),[.025,.975])
        close(stored["eligible_query_weighted_rate"]["mean"],np.mean(rates))
        close(stored["eligible_query_weighted_rate"]["bootstrap_95_interval"],ci)
    else:
        assert stored["eligible_query_weighted_rate"]["mean"] is None
        ci=[0.,0.]
    existence=success_contexts>=10
    prevalence=success_contexts>=30 and bool(rates) and np.mean(rates)>=.20 and ci[0]>.10
    assert stored["causal_existence_gate"]==existence
    assert stored["prevalence_gate"]==prevalence
    assert stored["modulation_gate"]==(modulation>=10)
    threshold=float(np.median([value for value,_ in overlaps])) if overlaps else None
    assert stored["overlap_development_median"]==threshold
    assert stored["overlap_low_contexts"]==len({q for score,q in overlaps if score<=threshold})
    assert stored["overlap_high_contexts"]==len({q for score,q in overlaps if score>threshold})
    audit["datasets"][dataset]={"source_archive_files":archive_count,"smoke_exact_repeat":True,
        "lock_before_outcomes":True,"qualified_contexts":success_contexts,"physical_cancellation_events":qualified_count,
        "causal_existence_gate":existence,"modulation_gate":modulation>=10}
assert analysis["replicated_causal_existence"]==all(row["causal_existence_gate"] for row in audit["datasets"].values())
assert analysis["replicated_modulation"]==all(row["modulation_gate"] for row in audit["datasets"].values())
variation=all(min(row["overlap_low_contexts"],row["overlap_high_contexts"])>=20 for row in analysis["datasets"].values())
assert analysis["prospective_stage_eligible"]==(analysis["replicated_causal_existence"] and analysis["replicated_modulation"] and variation)
audit["status"]="PASS"
text=json.dumps(audit,indent=2,sort_keys=True)
(RESULTS/"tgat_exact_cancellation_audit.json").write_text(text+"\n")
Path(__file__).with_name("audit_output.json").write_text(text+"\n")
print(text)
