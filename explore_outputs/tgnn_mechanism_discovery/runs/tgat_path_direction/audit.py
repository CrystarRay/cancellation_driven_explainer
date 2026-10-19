"""Recompute locked path scores, clustered metrics and intervention successes."""
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
RESULTS = BASE / "results"
SEED, TOL = 20261014, .01


def read(name):
    return json.loads((RESULTS / name).read_text())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def metric(actual, predicted):
    correct, totals, errors, confusion = [], [], [], np.zeros((3, 3), dtype=int)
    ranks = []
    for y, p in zip(actual, predicted):
        y, p = np.asarray(y), np.asarray(p)
        selected = np.abs(y) >= TOL
        correct.append(int(np.sum(np.sign(y[selected]) == np.sign(p[selected]))))
        totals.append(int(selected.sum()))
        errors.append(float(np.abs(y - p).mean()) if len(y) else 0.)
        yc = np.where(np.abs(y) < TOL, 1, np.where(y > 0, 2, 0))
        pc = np.where(np.abs(p) < TOL, 1, np.where(p > 0, 2, 0))
        np.add.at(confusion, (yc, pc), 1)
        if len(y) > 1 and len(set(y)) > 1 and len(set(p)) > 1:
            ranks.append(float(spearmanr(y, p).statistic))
    correct, totals = np.array(correct), np.array(totals)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(actual), (10000, len(actual)))
    denominator = totals[draws].sum(1)
    good = denominator > 0
    bootstrap = correct[draws].sum(1)[good] / denominator[good]
    return {"meaningful_events": int(totals.sum()), "meaningful_contexts": int(np.sum(totals > 0)),
            "correct_directions": int(correct.sum()),
            "direction_accuracy": float(correct.sum() / totals.sum()) if totals.sum() else None,
            "cluster_bootstrap_95_interval": np.quantile(bootstrap, [.025, .975]).tolist() if len(bootstrap) else None,
            "all_event_mae_case_mean": float(np.mean([e for e, y in zip(errors, actual) if len(y)])) if any(len(y) for y in actual) else None,
            "three_class_confusion": confusion.tolist(),
            "case_mean_rank_correlation": float(np.mean(ranks)) if ranks else None}


def check_metric(stored, actual, predicted):
    derived = metric(actual, predicted)
    for key, value in derived.items():
        if value is None:
            assert stored[key] is None, key
        else:
            close(stored[key], value)


def boot_mean(values):
    values = np.asarray(values)
    rng = np.random.default_rng(SEED)
    samples = rng.choice(values, (10000, len(values))).mean(1)
    return float(values.mean()), np.quantile(samples, [.025, .975]).tolist()


locked_path = RESULTS / "tgat_path_direction_lock.json"
locked = read(locked_path.name)
analysis = read("tgat_path_direction_analysis.json")
assert locked["protocol_sha256"] == sha(BASE / "PREREG_TGAT_PATH_DIRECTION.md")
audit = {"script_sha256": sha(__file__), "lock_sha256": sha(locked_path), "datasets": {}}
for dataset in ("wikipedia", "reddit"):
    predicted_path = RESULTS / f"{dataset}_path_direction_predictions.json"
    outcome_path = RESULTS / f"{dataset}_path_direction_outcomes.json"
    p, y = read(predicted_path.name), read(outcome_path.name)
    assert sha(predicted_path) == locked["datasets"][dataset]["predictions_sha256"]
    assert sha(predicted_path) == analysis["datasets"][dataset]["predictions_sha256"]
    assert sha(outcome_path) == analysis["datasets"][dataset]["outcomes_sha256"]
    for path, digest in p["provenance"].items():
        assert sha(ROOT / path) == digest, path
    archive_count = 0
    with tarfile.open(str(predicted_path) + ".sources.tar.gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == p["provenance"][member.name]
                archive_count += 1
    selection = read(f"{dataset}_path_direction_selection.json")
    assert len(selection["holdout"]) == 100 and len(selection["development"]) == 20
    contexts = {row["context_node"] for row in selection["holdout"]}
    targets = {row["target"]["event_id"] for row in selection["holdout"]}
    assert len(contexts) == len(targets) == 100
    assert not contexts & set(selection["excluded_contexts"])
    assert not targets & set(selection["excluded_targets"])
    for path, digest in selection["input_hashes"].items():
        assert sha(ROOT / path) == digest
    smoke_path = RESULTS / f"{dataset}_path_direction_smoke2.json"
    smoke = read(smoke_path.name)
    assert smoke["holdout"] == y["holdout"][:2]
    assert predicted_path.stat().st_mtime_ns < locked_path.stat().st_mtime_ns < smoke_path.stat().st_mtime_ns < outcome_path.stat().st_mtime_ns
    assert y["lock_sha256"] == smoke["lock_sha256"] == sha(locked_path)
    for split in ("development", "holdout"):
        assert [row["probe"] for row in p[split]] == selection[split]
        assert [row["probe"]["target"]["event_id"] for row in p[split]] == [row["target_event_id"] for row in y[split]]
        hist_y, hist_p, hist_scramble, full_y, full_p, full_frozen = [], [], [], [], [], []
        hist_v, hist_nv, full_v, full_nv, imp_y, imp_p = [], [], [], [], [], []
        flip_rows = []
        event_count = 0
        for predicted, actual in zip(p[split], y[split]):
            panel = predicted["panel"]
            event_count += len(panel)
            assert len(panel) == len(set(panel))
            boundary = {predicted["probe"]["retimed_event_id"], predicted["probe"]["displaced_event_id"]}
            assert not set(panel) & boundary
            for condition, values in predicted["predictions"].items():
                assert set(values["events"]) == {str(event) for event in panel}
                for key, value in values["events"].items():
                    total = sum(value["terms"].values())
                    v = sum(x for name, x in value["terms"].items() if name.endswith("/value"))
                    root = sum(x for name, x in value["terms"].items() if name.endswith("/root"))
                    for field, expected in (("history", total), ("value", v), ("root", root),
                                            ("all", value["frozen"] + total),
                                            ("value_only", value["frozen"] + v),
                                            ("no_value", value["frozen"] + total - v)):
                        close(value[field], expected)
                assert values["errors"]["baseline_replay"] <= 1e-6
            row_hy, row_hp, row_hs, row_fy, row_fp, row_ff = [], [], [], [], [], []
            row_hv, row_hnv, row_fv, row_fnv, row_iy, row_ip = [], [], [], [], [], []
            for event in panel:
                key = str(event)
                a = predicted["predictions"]["crossing_outside"]["events"][key]
                b = predicted["predictions"]["crossing_inside"]["events"][key]
                cross = predicted["cross"][key]
                terms = {name: b["terms"].get(name, 0) - a["terms"].get(name, 0)
                         for name in sorted(set(a["terms"]) | set(b["terms"]))}
                for name, term in terms.items():
                    close(cross["terms"][name], term)
                close(cross["history"], sum(terms.values()))
                budget = sum(abs(x) for x in terms.values())
                close(cross["budget"], budget)
                close(cross["coherence"], abs(sum(terms.values())) / max(budget, 1e-12))
                for name in ("all", "frozen", "value_only", "no_value", "history"):
                    close(cross[name], b[name] - a[name])
                seed_bytes = hashlib.sha256(f"{SEED}:{predicted['probe']['target']['event_id']}:{event}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
                close(cross["scrambled_history"], np.dot(rng.choice([-1., 1.], len(terms)), np.abs(list(terms.values()))))
                full = actual["effects"]["crossing_inside"][key] - actual["effects"]["crossing_outside"][key]
                row_hy.append(full - cross["frozen"]); row_hp.append(cross["history"]); row_hs.append(cross["scrambled_history"])
                row_fy.append(full); row_fp.append(cross["all"]); row_ff.append(cross["frozen"])
                row_hv.append(cross["value_only"] - cross["frozen"]); row_hnv.append(cross["no_value"] - cross["frozen"])
                row_fv.append(cross["value_only"]); row_fnv.append(cross["no_value"])
                row_iy.append(abs(actual["effects"]["crossing_inside"][key]) - abs(actual["effects"]["crossing_outside"][key]))
                row_ip.append(cross["importance"])
            for target_list, values in ((hist_y,row_hy),(hist_p,row_hp),(hist_scramble,row_hs),
                (full_y,row_fy),(full_p,row_fp),(full_frozen,row_ff),(hist_v,row_hv),(hist_nv,row_hnv),
                (full_v,row_fv),(full_nv,row_fnv),(imp_y,row_iy),(imp_p,row_ip)):
                target_list.append(values)
            for name, error in actual["maximum_errors"].items():
                assert error <= (1e-6 if name == "baseline_identity" else 1e-5), (name,error)
            chosen = predicted["intervention"]
            if chosen is None:
                assert actual["intervention"] is None
                continue
            options = []
            for candidate in predicted["tested_candidates"]:
                for condition, match in candidate["matching"].items():
                    for name, reference_norm in match["original_norms"].items():
                        error = abs(match["rebound_norms"][name] / max(reference_norm, 1e-12) - 1)
                        close(match["relative_norm_errors"][name], error)
                        assert error <= .02
                for score in candidate["scores"]:
                    flip = score["original"] * score["rebound"] < 0 and min(abs(score["original"]),abs(score["rebound"])) >= TOL
                    assert flip == score["predicted_flip"]
                    strength = min(abs(score["original"]),abs(score["rebound"])) if flip else 0.
                    rank = (int(flip), strength if flip else abs(score["shift"]), -candidate["index"], -score["event_id"])
                    options.append((rank,candidate["index"],score["event_id"]))
            selected = max(options)
            assert selected[1:] == (chosen["index"], chosen["focal_event_id"])
            event, key = chosen["focal_event_id"], str(chosen["focal_event_id"])
            old = actual["effects"]["crossing_inside"][key] - actual["effects"]["crossing_outside"][key] - predicted["cross"][key]["frozen"]
            new = (actual["intervention"]["effects"]["crossing_inside"] - actual["intervention"]["effects"]["crossing_outside"]
                   - (chosen["predictions"]["crossing_inside"]["events"][key]["frozen"] - predicted["predictions"]["crossing_outside"]["events"][key]["frozen"]))
            success = (chosen["predicted_flip"] and abs(old) >= TOL and abs(new) >= TOL
                       and np.sign(old) == np.sign(chosen["predicted_original"]) and np.sign(new) == np.sign(chosen["predicted_rebound"]))
            flip_rows.append((chosen["predicted_flip"], bool(success), old, new))
        record = analysis["datasets"][dataset][split]
        assert record["event_count"] == event_count
        for name, values in (("all",hist_p),("value_only",hist_v),("no_value",hist_nv),("scrambled",hist_scramble),
                             ("frozen",[[0.]*len(row) for row in hist_y])):
            check_metric(record["natural"]["history"][name], hist_y, values)
        for name, values in (("all",full_p),("value_only",full_v),("no_value",full_nv),("frozen",full_frozen)):
            check_metric(record["natural"]["full"][name], full_y, values)
        check_metric(record["natural"]["importance"]["all"], imp_y, imp_p)
        for name, field in (("path_count", "count_change"), ("attention_exposure", "exposure_change")):
            values = [[row["cross"][str(event)][field] for event in row["panel"]] for row in p[split]]
            check_metric(record["natural"]["importance"][name], imp_y, values)
        for name in ("ancestor", "root", "deep_only", "shared"):
            subset_y, subset_p = [], []
            for planned, ys, ps in zip(p[split], hist_y, hist_p):
                indices = [i for i,event in enumerate(planned["panel"]) if planned["strata"][str(event)][name]]
                subset_y.append([ys[i] for i in indices]); subset_p.append([ps[i] for i in indices])
            check_metric(record["strata"][name], subset_y, subset_p)
        for route in ("value", "root"):
            route_y, route_p = [], []
            for planned, actual in zip(p[split], y[split]):
                ys, ps = [], []
                for event in planned["diagnostic_ids"]:
                    key = str(event)
                    ys.append(actual["path_clamps"]["crossing_inside"][key][route]
                              - actual["path_clamps"]["crossing_outside"][key][route])
                    ps.append(planned["predictions"]["crossing_inside"]["events"][key][route]
                              - planned["predictions"]["crossing_outside"]["events"][key][route])
                route_y.append(ys); route_p.append(ps)
            check_metric(record["path_clamps"][route], route_y, route_p)
        full_improvement = [np.mean(np.abs(np.array(ys)-ps0)-np.abs(np.array(ys)-ps1))
                            for ys,ps1,ps0 in zip(full_y,full_p,full_frozen)]
        full_mean, full_interval = boot_mean(full_improvement)
        close(record["full_mae_improvement_over_frozen"]["case_mean_mae_improvement"], full_mean)
        close(record["full_mae_improvement_over_frozen"]["cluster_bootstrap_95_interval"], full_interval)
        improvement = [np.mean(np.abs(np.array(y)-s)-np.abs(np.array(y)-p)) for y,p,s in zip(hist_y,hist_p,hist_scramble)]
        mean, interval = boot_mean(improvement)
        close(record["mae_improvement_over_scrambled"]["case_mean_mae_improvement"],mean)
        close(record["mae_improvement_over_scrambled"]["cluster_bootstrap_95_interval"],interval)
        primary = record["natural"]["history"]["all"]
        natural_gate = (primary["meaningful_contexts"] >=30 and primary["direction_accuracy"] >=.65
                        and primary["cluster_bootstrap_95_interval"][0] > .50 and interval[0] > 0)
        assert record["natural_gate"] == natural_gate
        flips = [success for selected,success,_old,_new in flip_rows if selected]
        assert record["flips"]["count"] == len(flips)
        assert record["flips"]["successes"] == sum(flips)
        if flips:
            rate, ci = boot_mean(flips)
            close(record["flips"]["success_rate"],rate)
            close(record["flips"]["bootstrap_95_interval"],ci)
        flip_gate = (natural_gate and len(flips) >=20 and record["flips"]["success_rate"] >=.60
                     and record["flips"]["bootstrap_95_interval"][0] > .50)
        assert record["directed_intervention_gate"] == flip_gate
    descriptive = read("tgat_path_direction_controls.json")["datasets"][dataset]
    assert descriptive["predictions_sha256"] == sha(predicted_path)
    assert descriptive["outcomes_sha256"] == sha(outcome_path)
    control_values = {name: [] for name in ("crossing", "outside_control", "inside_control", "crossing_excess")}
    for planned, actual, stored in zip(p["holdout"], y["holdout"], descriptive["cases"]):
        assert stored["target_event_id"] == actual["target_event_id"]
        for name, start, end in (("crossing", "crossing_outside", "crossing_inside"),
                                ("outside_control", "outside_control", "crossing_outside"),
                                ("inside_control", "crossing_inside", "inside_control")):
            norm = sum(abs(actual["effects"][end][str(event)] - actual["effects"][start][str(event)]
                           - planned["predictions"][end]["events"][str(event)]["frozen"]
                           + planned["predictions"][start]["events"][str(event)]["frozen"])
                       for event in planned["panel"]) / len(planned["panel"])
            close(stored[name], norm)
            control_values[name].append(norm)
        excess = stored["crossing"] - max(stored["outside_control"], stored["inside_control"])
        close(stored["crossing_excess"], excess)
        control_values["crossing_excess"].append(excess)
    for name, values in control_values.items():
        rng = np.random.default_rng(SEED)
        ci = np.quantile(np.median(rng.choice(values,(10000,len(values))),1),[.025,.975])
        close(descriptive["summaries"][name]["median"],np.median(values))
        close(descriptive["summaries"][name]["median_case_bootstrap_95_interval"],ci)
    assert descriptive["flip_categories"]["success"] == analysis["datasets"][dataset]["holdout"]["flips"]["successes"]
    assert sum(descriptive["flip_categories"].values()) == analysis["datasets"][dataset]["holdout"]["flips"]["count"]
    shift_actual, shift_predicted = [], []
    for planned, actual in zip(p["holdout"], y["holdout"]):
        chosen = planned["intervention"]
        if chosen is None:
            continue
        key = str(chosen["focal_event_id"])
        original = actual["effects"]["crossing_inside"][key] - actual["effects"]["crossing_outside"][key] - planned["cross"][key]["frozen"]
        rebound = (actual["intervention"]["effects"]["crossing_inside"] - actual["intervention"]["effects"]["crossing_outside"]
                   - chosen["predictions"]["crossing_inside"]["events"][key]["frozen"]
                   + planned["predictions"]["crossing_outside"]["events"][key]["frozen"])
        shift_actual.append([rebound-original]); shift_predicted.append([chosen["predicted_shift"]])
    check_metric(analysis["datasets"][dataset]["holdout"]["intervention_shift"],shift_actual,shift_predicted)
    audit["datasets"][dataset] = {"new_contexts":100,"development_contexts":20,"source_archive_files":archive_count,
        "no_prior_context_or_target_overlap":True,"smoke_exact_repeat":True,"prediction_lock_before_labels":True,
        "natural_gate":analysis["datasets"][dataset]["holdout"]["natural_gate"],
        "intervention_gate":analysis["datasets"][dataset]["holdout"]["directed_intervention_gate"]}
assert analysis["replicated_natural_direction"] == all(row["natural_gate"] for row in audit["datasets"].values())
assert analysis["replicated_directed_intervention"] == all(row["intervention_gate"] for row in audit["datasets"].values())
audit["status"] = "PASS"
output = json.dumps(audit,indent=2,sort_keys=True)
(RESULTS / "tgat_path_direction_audit.json").write_text(output + "\n")
Path(__file__).with_name("audit_output.json").write_text(output + "\n")
print(output)
