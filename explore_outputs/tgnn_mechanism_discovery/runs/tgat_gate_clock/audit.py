"""Independent raw arithmetic and provenance audit of gate-clock/oracle runs."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/"explore_outputs/tgnn_mechanism_discovery"
RESULTS=BASE/"results"
SEED=20261015
TIMES=("outside_control","crossing_outside","crossing_inside","inside_control")


def read(name): return json.loads((RESULTS/name).read_text())


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def close(a,b): np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)


def median_record(values):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(SEED)
    ci=np.quantile(np.median(rng.choice(values,(10000,len(values))),axis=1),[.025,.975])
    return {"median":float(np.median(values)),"bootstrap_95_interval":ci.tolist(),
            "positive_count":int(np.sum(values>0)),"above_point01_count":int(np.sum(values>.01)),"case_count":len(values)}


def validate_sources(dataset,kind):
    plans_path=RESULTS/f"{dataset}_{kind}_plans.json"
    lock_path=RESULTS/f"{dataset}_{kind}_lock.json"
    plans,locked=read(plans_path.name),read(lock_path.name)
    assert locked["plans_sha256"]==sha(plans_path)
    assert locked["protocol_sha256"]==sha(BASE/"PREREG_TGAT_GATE_CLOCK.md")
    for relative,digest in plans["provenance"].items(): assert sha(ROOT/relative)==digest,relative
    count=0
    with tarfile.open(str(plans_path)+".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==plans["provenance"][member.name]
                count+=1
    smoke_path=RESULTS/f"{dataset}_{kind}_smoke2.json"
    outcome_path=RESULTS/f"{dataset}_{kind}_outcomes.json"
    smoke,actual=read(smoke_path.name),read(outcome_path.name)
    assert smoke["cases"]==actual["cases"][:2]
    assert smoke["lock_sha256"]==actual["lock_sha256"]==sha(lock_path)
    assert plans_path.stat().st_mtime_ns<lock_path.stat().st_mtime_ns<smoke_path.stat().st_mtime_ns<outcome_path.stat().st_mtime_ns
    assert len(plans["cases"])==len(actual["cases"])==100
    assert locked["case_count"]==100
    assert [p["probe"]["target"]["event_id"] for p in plans["cases"]]==[y["target_event_id"] for y in actual["cases"]]
    return plans,actual,count


gate_analysis=read("tgat_gate_clock_analysis.json")
oracle_analysis=read("tgat_reversal_oracle_analysis.json")
old_analysis=read("tgat_path_direction_analysis.json")
assert gate_analysis["analysis_script_sha256"]==sha(Path(__file__).with_name("analyze.py"))
audit={"datasets":{},"script_sha256":sha(__file__)}
for dataset in ("wikipedia","reddit"):
    plans,actual,gate_archive=validate_sources(dataset,"gate_clock")
    oldp=read(f"{dataset}_path_direction_predictions.json")["holdout"]
    oldy=read(f"{dataset}_path_direction_outcomes.json")["holdout"]
    summary=gate_analysis["datasets"][dataset]
    assert summary["outcomes_sha256"]==sha(RESULTS/f"{dataset}_gate_clock_outcomes.json")
    values=[]
    kinds={kind:{key:[] for key in ("C","G","T","I","outside_control","inside_control")}
           for kind in ("full","frozen","recursive")}
    natural_generic={kind:{key:[] for key in ("natural_generic_raw_mean_distance","natural_generic_nl1","natural_generic_cosine","generic_natural_norm_ratio")}
                     for kind in kinds}
    fanouts=[]
    for p,y,op,oy in zip(plans["cases"],actual["cases"],oldp,oldy):
        assert p["probe"]==op["probe"]
        assert set(p["panel"])<=set(op["panel"])
        assert y["panel"]==p["panel"]
        assert not {p["probe"]["retimed_event_id"],p["probe"]["displaced_event_id"],0}&set(p["panel"])
        lower_sets=[]
        for name,roots in p["root_ids"].items():
            assert set(np.asarray(roots).ravel())==set(np.asarray(p["windows"][int(name[1])]).ravel())
            all_ids=set(np.asarray(roots).ravel())
            for group in p["lower_ids"][name]: all_ids.update(np.asarray(group).ravel())
            assert set(p["panel"])<=all_ids
            for side in (0,1): close(p["lower_ids"][name][side*2][0],roots[side])
        for t in TIMES:
            g=0 if t in TIMES[:2] else 1
            close(p["baseline_logits"][f"g{g}/{t}"],op["baseline_logits"][t])
            for event in p["panel"]: close(y["full"][f"g{g}/{t}"][str(event)],oy["effects"][t][str(event)])
        bykind={"full":y["full"],"frozen":y["frozen"],"recursive":{
            name:{key:y["full"][name][key]-y["frozen"][name][key] for key in y["full"][name]} for name in y["full"]}}
        for kind,profiles in bykind.items():
            vectors={name:[] for name in kinds[kind]}
            for event in p["panel"]:
                key=str(event)
                g=[profiles[f"g1/{t}"][key]-profiles[f"g0/{t}"][key] for t in TIMES]
                c=profiles["g1/crossing_inside"][key]-profiles["g0/crossing_outside"][key]
                clock=profiles["g0/crossing_inside"][key]-profiles["g0/crossing_outside"][key]
                i=g[2]-g[1]
                close(c,g[1]+clock+i)
                for name,value in zip(vectors,(c,g[1],clock,i,g[1]-g[0],g[3]-g[2])): vectors[name].append(value)
            norms={key:float(np.mean(np.abs(vector))) for key,vector in vectors.items()}
            for name,value in vectors.items(): close(y["derived"][kind]["vectors"][name],value)
            for name,value in norms.items():
                close(y["derived"][kind]["norms"][name],value)
                kinds[kind][name].append(value)
            excess=norms["I"]-max(norms["outside_control"],norms["inside_control"])
            close(y["derived"][kind]["excess"],excess)
            if kind=="recursive": values.append(excess)
            c,g=np.asarray(vectors["C"]),np.asarray(vectors["G"])
            denominator=np.linalg.norm(c)*np.linalg.norm(g)
            ng={"natural_generic_raw_mean_distance":float(np.mean(np.abs(c-g))),
                "natural_generic_nl1":float(np.abs(c-g).sum()/max(np.abs(c).sum()+np.abs(g).sum(),1e-12)),
                "natural_generic_cosine":float(np.dot(c,g)/denominator) if denominator else None,
                "generic_natural_norm_ratio":norms["G"]/max(norms["C"],1e-12)}
            for name,value in ng.items():
                if value is not None:
                    close(y["derived"][kind][name],value); natural_generic[kind][name].append(value)
        count=0
        roots=set(np.asarray(p["windows"][0]).ravel())&set(np.asarray(p["windows"][1]).ravel())
        roots-={0,p["probe"]["retimed_event_id"],p["probe"]["displaced_event_id"]}
        for gate in (0,1):
            for side in (0,1):
                maps=[]
                for t in ("crossing_outside","crossing_inside"):
                    name=f"g{gate}/{t}"
                    maps.append({event:set(p["lower_ids"][name][side*2+1][index])-{0}
                                 for index,event in enumerate(p["root_ids"][name][side]) if event in roots})
                count+=sum(maps[0][event]!=maps[1][event] for event in maps[0])
        assert count==p["fanout"]["score"]
        fanouts.append(count)
        for key,error in y["maximum_errors"].items(): assert error<=(1e-6 if key=="baseline_identity" else 1e-5)
    primary=median_record(values)
    assert primary==summary["primary_recursive_excess"]
    assert fanouts==summary["fanout_values"]
    for kind in kinds:
        for key,data in kinds[kind].items():
            for name,value in median_record(data).items(): close(summary["summary"][kind][key][name],value)
        for key,data in natural_generic[kind].items():
            for name,value in median_record(data).items(): close(summary["natural_generic"][kind][key][name],value)
    gate=(primary["median"]>=.01 and primary["above_point01_count"]>=60 and primary["bootstrap_95_interval"][0]>0)
    assert summary["strong_interaction_gate"]==gate

    op,oy,oracle_archive=validate_sources(dataset,"reversal_oracle")
    out=oracle_analysis["datasets"][dataset]
    assert out["outcomes_sha256"]==sha(RESULTS/f"{dataset}_reversal_oracle_outcomes.json")
    all_caps=[]
    predicted_caps=[]
    eligible_total,tested_total,no_eligible=0,0,0
    for planned,row,previous,prior in zip(op["cases"],oy["cases"],oldp,oldy):
        assert planned["probe"]==previous["probe"]
        assert row["panel"]==previous["panel"]
        candidates=row["candidates"]
        assert len(candidates)==len(previous["matching_candidates"])
        caps={name:False for name in row["capabilities"]}
        ranks=[]
        locked=previous["intervention"]
        found_locked=False
        for candidate,input_candidate in zip(candidates,previous["matching_candidates"]):
            index=candidate["index"]
            assert candidate["permutation"]==input_candidate["permutation"]
            assert candidate["prefilter_passed"]==input_candidate["valid"]
            assert candidate["original_tested"]==(index in row["original_tested_indices"])
            if not candidate["eligible"]: continue
            assert candidate["prefilter_passed"]
            for t,match in candidate["matching"].items():
                for name,reference in match["original_norms"].items():
                    err=abs(match["rebound_norms"][name]/max(reference,1e-12)-1)
                    close(match["relative_norm_errors"][name],err)
                    assert err<=.02
            eligible_total+=1
            for event_row in candidate["events"]:
                event=event_row["event_id"]; key=str(event)
                original=prior["effects"]["crossing_inside"][key]-prior["effects"]["crossing_outside"][key]-previous["cross"][key]["frozen"]
                full_c=candidate["effects"]["crossing_inside"][key]-prior["effects"]["crossing_outside"][key]
                rebound=full_c-(candidate["frozen"]["crossing_inside"][key]-previous["predictions"]["crossing_outside"]["events"][key]["frozen"])
                shift=rebound-original
                ctl=(candidate["effects"]["inside_control"][key]-prior["effects"]["inside_control"][key]
                     -candidate["frozen"]["inside_control"][key]+previous["predictions"]["inside_control"]["events"][key]["frozen"])
                flip=original*rebound<0 and min(abs(original),abs(rebound))>=.01
                for field,value in (("original_R",original),("rebound_R",rebound),("shift",shift),("rebound_C",full_c),
                                    ("inside_time_control_shift",ctl-shift),("control_adjusted_shift",abs(shift)-abs(ctl-shift))): close(event_row[field],value)
                assert event_row["actual_flip"]==flip
                caps["pool64_any_event"]|=bool(flip)
                caps["pool64_control_qualified"]|=bool(flip and abs(shift)-abs(ctl-shift)>=.01)
                if candidate["original_tested"]:
                    caps["original8_any_event"]|=bool(flip)
                    if event==row["focal_event_id"]: caps["original8_same_focal"]|=bool(flip)
                if locked and index==locked["index"] and event==locked["focal_event_id"]:
                    found_locked=True
                    caps["locked_actual_flip"]=bool(flip)
                    caps["locked_corresponding_predicted_flip"]=bool(flip and row["original_predicted_flip"]
                        and np.sign(original)==np.sign(locked["predicted_original"])
                        and np.sign(rebound)==np.sign(locked["predicted_rebound"]))
                    for t in ("crossing_inside","inside_control"):
                        assert abs(candidate["effects"][t][key]-prior["intervention"]["effects"][t])<=1e-5
                ranks.append(((int(flip),min(abs(original),abs(rebound)) if flip else abs(shift),-index,-event),index,event))
        assert found_locked==(locked is not None)
        assert caps==row["capabilities"]
        assert not caps["original8_same_focal"] or caps["original8_any_event"]
        assert not caps["original8_any_event"] or caps["pool64_any_event"]
        all_caps.append(caps)
        if row["original_predicted_flip"]: predicted_caps.append(caps)
        tested_total+=len(row["original_tested_indices"])
        no_eligible+=not any(c["eligible"] for c in candidates)
        if ranks:
            selected=max(ranks)
            assert row["selected_oracle"]=={"index":selected[1],"event_id":selected[2]}
            validation=row["selected_native_validation"]
            candidate=candidates[selected[1]]; key=str(selected[2])
            for t in ("crossing_inside","inside_control"):
                assert abs(validation["effects"][t]-candidate["effects"][t][key])<=1e-5
                assert abs(validation["joint_null_effects"][t]-prior["effects"][t][key])<=1e-5
        else: assert row["selected_oracle"] is None
        for name,error in row["maximum_errors"].items(): assert error<=(1e-6 if name=="baseline_identity" else 1e-5)
    for name,records in (("all_cases",all_caps),("previous_predicted_flips",predicted_caps)):
        assert out[name]["case_count"]==len(records)
        for key in records[0]: assert out[name]["capability_counts"][key]==sum(row[key] for row in records)
    assert out["all_cases"]["eligible_candidate_total"]==eligible_total
    assert out["all_cases"]["original_tested_total"]==tested_total
    assert out["all_cases"]["no_eligible_cases"]==no_eligible
    assert out["previous_predicted_flips"]["capability_counts"]["locked_corresponding_predicted_flip"]==old_analysis["datasets"][dataset]["holdout"]["flips"]["successes"]
    audit["datasets"][dataset]={"case_count":100,"gate_source_archive_files":gate_archive,"oracle_source_archive_files":oracle_archive,
        "gate_smoke_exact":True,"oracle_smoke_exact":True,"locks_before_outcomes":True,
        "strong_interaction_gate":gate,"oracle_nested_capabilities_verified":True}
assert gate_analysis["replicated_strong_interaction"]==all(row["strong_interaction_gate"] for row in audit["datasets"].values())
if not gate_analysis["replicated_strong_interaction"]:
    assert not gate_analysis["stage_C_eligible"] and gate_analysis["stage_C_decision"]=="SKIP_STRONG_INTERACTION_GATE_FAILED"
audit["status"]="PASS"
text=json.dumps(audit,indent=2,sort_keys=True)
(RESULTS/"tgat_gate_clock_audit.json").write_text(text+"\n")
Path(__file__).with_name("audit_output.json").write_text(text+"\n")
print(text)
