"""Development test of event selection by a difference between aligned AGOPs."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from experiment import (SEED, expectation_gradient, setup, sha256_file,
                        target_from_id, vertices, write_json)


def masked_agop(values, contexts, keep):
    gradients = expectation_gradient(values, contexts * keep) * keep
    return gradients.T @ gradients / len(contexts)


def distance(reference, candidate, diagonal=False):
    if diagonal:
        reference, candidate = np.diag(reference), np.diag(candidate)
    return float(np.linalg.norm(reference-candidate) / max(np.linalg.norm(reference), 1e-15))


def greedy(get_matrix, n, diagonal=False):
    full = 2**n - 1
    reference = get_matrix(full)
    current = full
    chosen, trace = {}, []
    for count in range(n-1, 1, -1):
        candidates = [current ^ (1 << i) for i in range(n) if current & (1 << i)]
        scores = [(distance(reference, get_matrix(mask), diagonal), mask) for mask in candidates]
        score, current = min(scores)
        trace.append({"retained_count": count, "chosen_mask": current,
                      "proposals": [{"mask": mask, "matrix_distance": score} for score, mask in scores]})
        if count in (2, 4, 6):
            chosen[count] = current
    return chosen, trace


def prepare(source, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(source).resolve()
    parent = json.loads((source / "plan.json").read_text())
    audit = json.loads((source / "audit.json").read_text())
    if not audit["passed"] or audit["results_sha256"] != sha256_file(source / "results.json"):
        raise RuntimeError("Parent native audit is absent or stale")
    lock = {"source": str(source), "parent_anchor": parent["anchor"],
            "source_hashes": {name: sha256_file(source / name) for name in
                              ("plan.json", "results.json", "raw_tables.json", "audit.json")},
            "script_sha256": sha256_file(__file__),
            "estimator_sha256": sha256_file(BASE / "experiment.py"),
            "protocol_sha256": sha256_file(HERE / "PROTOCOL.md"),
            "status": "development_only_previously_inspected_targets"}
    write_json(out / "plan.json", lock)
    print(json.dumps({"locked": str(out / "plan.json")}))


def check_lock(output):
    lock = json.loads((Path(output) / "plan.json").read_text())
    source = Path(lock["source"])
    for name, digest in lock["source_hashes"].items():
        if sha256_file(source / name) != digest:
            raise RuntimeError(f"Parent artifact changed: {name}")
    for path, key in ((__file__, "script_sha256"), (HERE / "PROTOCOL.md", "protocol_sha256"),
                      (BASE / "experiment.py", "estimator_sha256")):
        if sha256_file(path) != lock[key]:
            raise RuntimeError(f"Locked source changed: {path}")
    return lock, source


def run(output):
    out = Path(output)
    lock, source = check_lock(out)
    if (out / "results.json").exists():
        raise FileExistsError("Preserve the existing comparison")
    raw = json.loads((source / "raw_tables.json").read_text())
    parent = json.loads((source / "results.json").read_text())
    bits = vertices(8)
    start = time.perf_counter()
    cases = []
    for old_case in parent["cases"]:
        event_id = old_case["event_id"]
        table = raw[str(event_id)]
        values = np.array(table["logits"])
        contexts = np.array(table["contexts"])[:16]
        matrices = {}

        def get_matrix(mask):
            if mask not in matrices:
                matrices[mask] = masked_agop(values, contexts, bits[mask])
            return matrices[mask]

        reference = get_matrix(255)
        np.testing.assert_allclose(reference, table["matrix"], atol=1e-12, rtol=0)
        full_sets, full_trace = greedy(get_matrix, 8)
        diag_sets, diag_trace = greedy(get_matrix, 8, diagonal=True)
        single_scores = [distance(reference, get_matrix(255 ^ (1 << i))) for i in range(8)]
        order = sorted(range(8), key=lambda i: (-single_scores[i], i))
        single_sets = {k: sum(1 << i for i in order[:k]) for k in (2, 4, 6)}
        rows = []
        for method, selections in (("delta_greedy", full_sets), ("delta_diagonal_greedy", diag_sets),
                                   ("delta_single_rank", single_sets)):
            for k, mask in sorted(selections.items()):
                value = float(values[mask])
                baseline = old_case["full_logit"]
                rows.append({"method": method, "k": k, "mask": mask, "logit": value,
                             "abs_logit_error": abs(value-baseline),
                             "abs_probability_error_pp": float(100*abs(1/(1+np.exp(-value))-1/(1+np.exp(-baseline)))),
                             "decision_agreement": float((value >= 0) == (baseline >= 0)),
                             "matrix_distance": distance(reference, get_matrix(mask)),
                             "diagonal_distance": distance(reference, get_matrix(mask), diagonal=True)})
        cases.append({"event_id": event_id, "full_logit": old_case["full_logit"],
                      "selections": rows, "single_event_scores": single_scores,
                      "greedy_trace": full_trace, "diagonal_trace": diag_trace,
                      "matrix_count": len(matrices), "expectation_gradients": 16*len(matrices),
                      "matrices": {str(mask): m.tolist() for mask, m in sorted(matrices.items())}})
    write_json(out / "results.json", {"cases": cases, "seconds": time.perf_counter()-start,
                                     "plan_sha256": sha256_file(out / "plan.json")})
    print(json.dumps({"cases": len(cases), "seconds": time.perf_counter()-start,
                      "matrices": sum(c["matrix_count"] for c in cases)}))


def audit(output):
    out = Path(output)
    _, source = check_lock(out)
    parent_plan = json.loads((source / "plan.json").read_text())
    result = json.loads((out / "results.json").read_text())
    if result["plan_sha256"] != sha256_file(out / "plan.json"):
        raise RuntimeError("Comparison plan changed")
    for asset in parent_plan["assets"].values():
        if sha256_file(asset["path"]) != asset["sha256"]:
            raise RuntimeError("Original model/data asset changed")
    _, data, model = setup(parent_plan["asset_root"])
    bits = vertices(8)
    raw = json.loads((source / "raw_tables.json").read_text())
    errors, calls = [], 0
    for case, original in zip(result["cases"], parent_plan["cases"], strict=True):
        event_id = case["event_id"]
        assert event_id == original["target"]["event_id"]
        target = target_from_id(data.events, event_id)
        background = set(original["support"]) - set(original["panel"])
        checks = {0, 255}
        for row in case["selections"]:
            if int(bits[row["mask"]].sum()) != row["k"]:
                raise RuntimeError("Retained-event budget mismatch")
            if abs(row["logit"]-raw[str(event_id)]["logits"][row["mask"]]) > 1e-12:
                raise RuntimeError("Table output mismatch")
            checks.add(row["mask"])
        for mask in sorted(checks):
            preserved = background | {event for i, event in enumerate(original["panel"]) if bits[mask, i]}
            observed = model.logit(target, preserved_event_ids=preserved)
            errors.append(abs(observed-raw[str(event_id)]["logits"][mask]))
            calls += 1
    status = {"passed": bool(max(errors) <= 1e-6), "native_forward_calls": calls,
              "max_logit_error": float(max(errors)), "separately_loaded_model": True,
              "results_sha256": sha256_file(out / "results.json")}
    write_json(out / "audit.json", status)
    if not status["passed"]:
        raise RuntimeError("Native replay failed")
    print(json.dumps(status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "audit"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default=str(BASE / "runs/pilot20"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.output)
    else:
        {"run": run, "audit": audit}[args.action](args.output)
