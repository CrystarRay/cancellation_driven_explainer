"""Finite-pool outcome-informed reversal diagnosis; never a prediction score."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .experiment import _condition_times
from .gate_clock import RESULTS, read_plan, save_plan
from .history_prediction import _load, _probe
from .model import sha256_file
from .organization_match import gap_vectors, match_metrics, orders
from .path_direction import SEED as PATH_SEED, TIMES, as_packet, capture, local_changes, top_score
from .tgat_why import _save


TOL = .01


def flipped(before, after):
    return bool(before * after < 0 and min(abs(before), abs(after)) >= TOL)


def reverse_summary(candidates, focal_event, original_indices):
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    capabilities = {"original8_same_focal": False, "original8_any_event": False,
                    "pool64_any_event": False, "pool64_control_qualified": False}
    choices = []
    for candidate in eligible:
        for row in candidate["events"]:
            flip = row["actual_flip"]
            capabilities["pool64_any_event"] |= flip
            capabilities["pool64_control_qualified"] |= bool(flip and row["control_adjusted_shift"] >= TOL)
            if candidate["index"] in original_indices:
                capabilities["original8_any_event"] |= flip
                if row["event_id"] == focal_event:
                    capabilities["original8_same_focal"] |= flip
            rank = (int(flip), min(abs(row["original_R"]), abs(row["rebound_R"])) if flip else abs(row["shift"]),
                    -candidate["index"], -row["event_id"])
            choices.append((rank, candidate["index"], row["event_id"]))
    selected = max(choices) if choices else None
    return capabilities, (None if selected is None else {"index": selected[1], "event_id": selected[2]})


def prepare(dataset):
    path = RESULTS / f"{dataset}_path_direction_predictions.json"
    source = json.loads(path.read_text())
    plans = [{"probe": row["probe"], "panel": row["panel"],
              "original_indices": [candidate["index"] for candidate in row["tested_candidates"]],
              "focal_event_id": row["intervention"]["focal_event_id"] if row["intervention"] else None,
              "predicted_flip": bool(row["intervention"] and row["intervention"]["predicted_flip"])}
             for row in source["holdout"]]
    save_plan(dataset, "reversal_oracle", plans,
              [path, RESULTS / f"{dataset}_path_direction_outcomes.json", RESULTS / "tgat_path_direction_lock.json"])


def oracle_case(frozen, planned, old, actual):
    probe = _probe(planned["probe"])
    panel = planned["panel"]
    times = _condition_times(probe)
    baselines = {name: capture(frozen, probe, timestamp) for name, timestamp in times.items()}
    errors = {"baseline_identity": 0., "original_locked_repeat": 0., "selected_native_recomposition": 0., "joint_null": 0.}
    for name, state in baselines.items():
        errors["baseline_identity"] = max(errors["baseline_identity"], abs(state["logit"] - old["baseline_logits"][name]),
                                           abs(state["logit"] - top_score(frozen, state)[0]))
    old_inside = baselines["crossing_inside"]
    original_x, outside_a = as_packet(old_inside, probe), as_packet(baselines["crossing_outside"], probe)
    permutations = orders(original_x["packet"]["mask"].numpy(), PATH_SEED + probe.target.event_id)
    if len(permutations) != len(old["matching_candidates"]):
        raise RuntimeError("Frozen candidate generator changed size")
    original_rs = {str(event): actual["effects"]["crossing_inside"][str(event)]
                   - actual["effects"]["crossing_outside"][str(event)] - old["cross"][str(event)]["frozen"]
                   for event in panel}
    candidates = []
    locked = old["intervention"]
    locked_row = None
    for index, permutation in enumerate(permutations):
        previous = old["matching_candidates"][index]
        if previous["index"] != index or not np.array_equal(permutation, previous["permutation"]):
            raise RuntimeError("Candidate identity/order changed")
        record = {"index": index, "permutation": permutation.tolist(),
                  "original_tested": index in planned["original_indices"], "eligible": False,
                  "prefilter_passed": previous["valid"], "matching": {}}
        if not previous["valid"]:
            record["reason"] = "locked_input_geometry_prefilter"
            candidates.append(record)
            continue
        rebound, matching = {}, {}
        for name in ("crossing_inside", "inside_control"):
            rebound[name] = capture(frozen, probe, times[name], "rebound", permutation, reference=baselines[name])
            original, modified = as_packet(baselines[name], probe), as_packet(rebound[name], probe)
            ref = gap_vectors(frozen, outside_a, original, original["local"])
            new = gap_vectors(frozen, outside_a, modified, modified["local"])
            matching[name] = {**match_metrics(ref,new),
                              "original_norms": {key: float(np.linalg.norm(value)) for key,value in ref.items()},
                              "rebound_norms": {key: float(np.linalg.norm(value)) for key,value in new.items()}}
            errors["baseline_identity"] = max(errors["baseline_identity"], abs(top_score(frozen, rebound[name])[0] - rebound[name]["logit"]))
        record["matching"] = matching
        if any(match["maximum_norm_error"] > .02 for match in matching.values()):
            record["reason"] = "native_two_time_caliper"
            candidates.append(record)
            continue
        record["eligible"], record["reason"] = True, "all_fixed_input_calipers"
        effects, fixed = {}, {}
        for name, state in rebound.items():
            deltas = local_changes(frozen, state, panel)
            effects[name], fixed[name] = {}, {}
            for event in panel:
                changed = [group["local"] - delta for group,delta in zip(state["lower"],deltas[event])]
                effects[name][str(event)] = state["logit"] - top_score(frozen,state,event,changed=changed)[0]
                fixed[name][str(event)] = state["logit"] - top_score(frozen,state,event)[0]
        record["effects"], record["frozen"], record["events"] = effects, fixed, []
        for event in panel:
            key = str(event)
            outside_full = actual["effects"]["crossing_outside"][key]
            outside_fixed = old["predictions"]["crossing_outside"]["events"][key]["frozen"]
            full_c = effects["crossing_inside"][key] - outside_full
            rebound_r = full_c - (fixed["crossing_inside"][key] - outside_fixed)
            shift = rebound_r - original_rs[key]
            control_org_r = (effects["inside_control"][key] - actual["effects"]["inside_control"][key]
                             - fixed["inside_control"][key]
                             + old["predictions"]["inside_control"]["events"][key]["frozen"])
            record["events"].append({"event_id": event, "original_R": original_rs[key], "rebound_R": rebound_r,
                                      "rebound_C": full_c,
                                      "importance_change": abs(effects["crossing_inside"][key]) - abs(outside_full),
                                      "shift": shift, "inside_time_control_shift": control_org_r - shift,
                                      "control_adjusted_shift": abs(shift) - abs(control_org_r - shift),
                                      "actual_flip": flipped(original_rs[key],rebound_r)})
        if locked is not None and index == locked["index"]:
            key = str(locked["focal_event_id"])
            locked_row = next(row for row in record["events"] if row["event_id"] == locked["focal_event_id"])
            for name in ("crossing_inside", "inside_control"):
                errors["original_locked_repeat"] = max(errors["original_locked_repeat"],
                    abs(effects[name][key] - actual["intervention"]["effects"][name]))
        candidates.append(record)
    if locked is not None and locked_row is None:
        raise RuntimeError("Previous locked candidate is missing from exact oracle")
    capabilities, selected = reverse_summary(candidates, planned["focal_event_id"], planned["original_indices"])
    capabilities["locked_actual_flip"] = bool(locked_row and locked_row["actual_flip"])
    capabilities["locked_corresponding_predicted_flip"] = bool(locked_row and planned["predicted_flip"]
        and locked_row["actual_flip"] and np.sign(locked_row["original_R"]) == np.sign(locked["predicted_original"])
        and np.sign(locked_row["rebound_R"]) == np.sign(locked["predicted_rebound"]))
    validated = None
    if selected is not None:
        candidate = candidates[selected["index"]]
        event = selected["event_id"]
        key = str(event)
        validated = {"effects": {}, "joint_null_effects": {}}
        for name in TIMES:
            original = baselines[name]
            if name in TIMES[:2]:
                validated["effects"][name] = actual["effects"][name][key]
                validated["joint_null_effects"][name] = actual["effects"][name][key]
                continue
            before = capture(frozen,probe,times[name],"rebound",candidate["permutation"],reference=original)
            removed = capture(frozen,probe,times[name],"rebound",candidate["permutation"],deleted=event,reference=original)
            joint = capture(frozen,probe,times[name],"joint_null",candidate["permutation"],reference=original)
            joint_removed = capture(frozen,probe,times[name],"joint_null",candidate["permutation"],deleted=event,reference=original)
            effect = before["logit"] - removed["logit"]
            null_effect = joint["logit"] - joint_removed["logit"]
            errors["selected_native_recomposition"] = max(errors["selected_native_recomposition"],
                abs(effect - candidate["effects"][name][key]))
            errors["joint_null"] = max(errors["joint_null"],abs(joint["logit"]-original["logit"]),
                                        abs(null_effect-actual["effects"][name][key]))
            validated["effects"][name], validated["joint_null_effects"][name] = effect, null_effect
    for name,error in errors.items():
        if error > (1e-6 if name=="baseline_identity" else 1e-5):
            raise RuntimeError(f"Oracle identity {name}: {error}")
    return {"target_event_id": probe.target.event_id, "panel": panel,
            "original_predicted_flip": planned["predicted_flip"], "focal_event_id": planned["focal_event_id"],
            "original_tested_indices": planned["original_indices"], "original_R": original_rs,
            "candidates": candidates, "capabilities": capabilities,
            "selected_oracle": selected, "selected_native_validation": validated, "maximum_errors": errors}


def evaluate(dataset, smoke):
    source, lock_hash = read_plan(dataset,"reversal_oracle")
    old = json.loads((RESULTS/f"{dataset}_path_direction_predictions.json").read_text())["holdout"]
    actual = json.loads((RESULTS/f"{dataset}_path_direction_outcomes.json").read_text())["holdout"]
    _,_,frozen = _load(dataset)
    output = RESULTS/f"{dataset}_reversal_oracle_{'smoke2' if smoke else 'outcomes'}.json"
    if output.exists():
        raise RuntimeError("Never overwrite complete oracle outcomes")
    result = {"dataset":dataset,"lock_sha256":lock_hash,"cases":[]}
    started = time.monotonic()
    for index,planned in enumerate(source["cases"][:2] if smoke else source["cases"]):
        if planned["probe"]["target"]["event_id"] != actual[index]["target_event_id"]:
            raise RuntimeError("Original/oracle cases misaligned")
        result["cases"].append(oracle_case(frozen,planned,old[index],actual[index]))
        if (index+1)%10==0:
            print(json.dumps({"stage":"oracle_outcomes","dataset":dataset,"completed":index+1,
                              "seconds":time.monotonic()-started}),flush=True)
            _save(str(output)+".progress.json",result)
    result["elapsed_seconds"] = time.monotonic()-started
    _save(output,result)


def summarize_cases(cases):
    keys = list(cases[0]["capabilities"]) if cases else []
    return {"case_count":len(cases),
            "capability_counts":{key:sum(row["capabilities"][key] for row in cases) for key in keys},
            "eligible_candidate_total":sum(sum(candidate["eligible"] for candidate in row["candidates"]) for row in cases),
            "original_tested_total":sum(len(row["original_tested_indices"]) for row in cases),
            "no_eligible_cases":sum(not any(candidate["eligible"] for candidate in row["candidates"]) for row in cases)}


def analyze():
    result = {"scope":"Outcome-informed finite-pool capability, not prediction performance.","datasets":{}}
    prior_analysis = json.loads((RESULTS/"tgat_path_direction_analysis.json").read_text())
    for dataset in ("wikipedia","reddit"):
        read_plan(dataset,"reversal_oracle")
        path = RESULTS/f"{dataset}_reversal_oracle_outcomes.json"
        source = json.loads(path.read_text())
        smoke = json.loads((RESULTS/f"{dataset}_reversal_oracle_smoke2.json").read_text())
        if smoke["cases"] != source["cases"][:2]:
            raise RuntimeError("Oracle smoke/full repeat failed")
        rows = source["cases"]
        predicted = [row for row in rows if row["original_predicted_flip"]]
        summary = summarize_cases(rows)
        selected_summary = summarize_cases(predicted)
        if selected_summary["capability_counts"]["locked_corresponding_predicted_flip"] != prior_analysis["datasets"][dataset]["holdout"]["flips"]["successes"]:
            raise RuntimeError("Prior predicted-flip success not reproduced")
        result["datasets"][dataset] = {"all_cases":summary,"previous_predicted_flips":selected_summary,
            "maximum_errors":{name:max(row["maximum_errors"][name] for row in rows) for name in rows[0]["maximum_errors"]},
            "outcomes_sha256":sha256_file(path),"smoke_exact_repeat":True}
    _save(RESULTS/"tgat_reversal_oracle_analysis.json",result)
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","evaluate","analyze"))
    parser.add_argument("--dataset",choices=("wikipedia","reddit"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.stage=="prepare": prepare(args.dataset)
    elif args.stage=="evaluate": evaluate(args.dataset,args.smoke)
    else: analyze()


if __name__=="__main__":
    main()
