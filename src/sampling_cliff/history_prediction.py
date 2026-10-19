"""Prospective TGAT history-contrast prediction; frozen features precede outcomes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import tarfile
import time

import numpy as np
import torch

from .data import load_config, load_dataset
from .dependency import compare_profiles, deletion_profile
from .experiment import _condition_times
from .model import FrozenTGAT, sha256_file
from .overlay import RetimedNeighborFinder
from .root_attention import run_with_root_attention
from .schemas import BoundaryProbe, TargetEvent
from .selection import select_boundary_probes
from .tgat_why import _save
from .trace import occurrence_keys, trace_receptive_field


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "explore_outputs/tgnn_mechanism_discovery"
PROTOCOL = BASE / "PREREG_TGAT_HISTORY_PREDICTION.md"
FEATURES = ["history", "edge", "time", "full", "departing_attention"]
SEED = 20261014


def _probe(stored):
    return BoundaryProbe(target=TargetEvent(**stored["target"]),
                         **{key: value for key, value in stored.items() if key != "target"})


def _load(dataset):
    config = load_config(ROOT / f"configs/{dataset}_full_panel.yaml")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_dataset(config, ROOT)
    return config, data, FrozenTGAT(data, config, ROOT)


def contrast_scores(deltas, reference_slot_norms):
    """All components share a full-message scale; retain vector cancellation."""
    scale = max(float(np.sum(reference_slot_norms)), 1e-12)
    vectors = {key: np.asarray(value, dtype=np.float64) for key, value in deltas.items()}
    result = {key: float(np.linalg.norm(value) / scale) for key, value in vectors.items()}
    result["full"] = float(np.linalg.norm(sum(vectors.values())) / scale)
    return result


def extract_features(frozen, events, probe):
    """One outside forward plus incoming node's past; never evaluate inside."""
    finder = RetimedNeighborFinder(frozen.neighbor_finder,
                                  {probe.retimed_event_id: probe.crossing_outside_time})
    run = run_with_root_attention(frozen, probe.target, neighbor_finder=finder,
                                 side=probe.root_side)
    identity_error = abs(run.logit - frozen.logit(probe.target, neighbor_finder=finder))
    if identity_error > 1e-7:
        raise RuntimeError(f"Recorder/native mismatch: {identity_error}")
    state = run.state
    slot = state.slot(probe.displaced_event_id)
    if probe.retimed_event_id in state.event_ids[0]:
        raise RuntimeError("Incoming event unexpectedly admitted in outside features")
    row = events.iloc[probe.retimed_event_id - 1]
    endpoints = {int(row.u), int(row.i)}
    incoming_node, = endpoints - {probe.context_node}
    cutoff = float(np.float32(probe.crossing_outside_time))
    model = frozen.model
    original_finder = model.ngh_finder
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            incoming_history = model.tem_conv(np.asarray([incoming_node]),
                                             np.asarray([cutoff]), frozen.num_layers - 1)[0]
            incoming_time = model.time_encoder(torch.tensor(
                [[probe.target.timestamp - cutoff]], dtype=torch.float32,
                device=frozen.device))[0, 0]
    finally:
        model.ngh_finder = original_finder
    if model.ngh_finder is not original_finder:
        raise RuntimeError("Feature extraction did not restore the native finder")
    incoming = [incoming_history.cpu().double().numpy(),
                model.edge_raw_embed[probe.retimed_event_id].cpu().double().numpy(),
                incoming_time.cpu().double().numpy()]
    outside = [value[0].double().numpy() for value in (state.seq, state.seq_e, state.seq_t)]
    layer = model.attn_model_list[-1].multi_head_target
    weight = layer.w_vs.weight.detach().cpu().double().numpy()
    attention = state.attention.double().numpy()
    heads, count = attention.shape
    width = weight.shape[0] // heads
    offset = 0
    projected = []
    deltas = {}
    for name, candidate, values in zip(("history", "edge", "time"), incoming, outside):
        block = weight[:, offset:offset + values.shape[-1]]
        offset += values.shape[-1]
        messages = values @ block.T
        gap = block @ candidate - messages[slot]
        deltas[name] = (gap.reshape(heads, width) * attention[:, slot, None]).reshape(-1)
        projected.append(messages)
    full = sum(projected).reshape(count, heads, width)
    reference = np.linalg.norm((full * attention.T[:, :, None]).reshape(count, -1), axis=1)
    features = contrast_scores(deltas, reference)
    features["departing_attention"] = float(attention[:, slot].mean())
    if not np.isfinite(list(features.values())).all():
        raise RuntimeError("Nonfinite pre-crossing features")
    history_sets = {}
    for name, node, timestamp in (
        ("incoming", incoming_node, cutoff),
        ("departing", int(state.neighbor_nodes[0, slot]), float(state.event_times[0, slot])),
    ):
        _, ids, _ = finder.get_temporal_neighbor([node], [timestamp], frozen.num_neighbors)
        history_sets[name] = [int(value) for value in ids[0] if value]
    return {"probe": probe.to_dict(), "features": features,
            "outside_logit": run.logit, "native_identity_error": identity_error,
            "feature_audit": {"weighted_component_deltas": {
                key: value.tolist() for key, value in deltas.items()},
                "reference_slot_norms": reference.tolist(),
                "departing_attention_per_head": attention[:, slot].tolist(),
                "history_event_ids": history_sets,
                "incoming_cutoff": cutoff}}


def prepare(dataset, count):
    started = time.monotonic()
    config, data, frozen = _load(dataset)
    old_path = BASE / f"results/{dataset}_full_panel100.json"
    labels_path = BASE / f"results/{dataset}_full_panel100_fixed_window.json"
    old = json.loads(old_path.read_text())
    labels = {row["target_event_id"]: row["fixed_window_nonboundary_excess"]
              for row in json.loads(labels_path.read_text())["case_rows"]}
    manifests = sorted(BASE.glob(f"{dataset}_*selection.json"))
    # Exclude our newly generated manifest too on a rerun, rather than silently
    # selecting another holdout. It lives in results/, outside this glob.
    excluded_contexts, excluded_targets = set(), set()
    for path in manifests:
        for row in json.loads(path.read_text())["selected"]:
            excluded_contexts.add(row["context_node"])
            excluded_targets.add(row["target_event_id"])
    all_probes, structural = select_boundary_probes(
        data.events, frozen.neighbor_finder, dataset=dataset, seed=int(config["seed"]),
        test_start_ratio=float(config["pilot"]["test_start_ratio"]),
        target_count=len(data.events), k=frozen.num_neighbors)
    selected = [probe for probe in all_probes if probe.context_node not in excluded_contexts
                and probe.target.event_id not in excluded_targets][:count]
    if len(selected) != count:
        raise RuntimeError("Not enough new contexts; do not change the selection rule")
    manifest = {"dataset": dataset, "count": count, "method": structural["method"],
                "seed": config["seed"], "excluded_contexts": sorted(excluded_contexts),
                "excluded_targets": sorted(excluded_targets),
                "exclusion_manifest_hashes": {str(p.relative_to(ROOT)): sha256_file(p)
                                              for p in manifests},
                "selected": [probe.to_dict() for probe in selected]}
    manifest_path = BASE / f"results/{dataset}_history_prediction_selection.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Attempt to replace a frozen holdout manifest")
    _save(manifest_path, manifest)
    source_paths = [*sorted((ROOT / "src/sampling_cliff").glob("*.py")),
                    *sorted((ROOT / "tests").glob("*.py")),
                    *sorted((ROOT / "vendor").rglob("*.py")), PROTOCOL,
                    ROOT / f"configs/{dataset}_full_panel.yaml"]
    output_path = BASE / f"results/{dataset}_history_prediction_features.json"
    with tarfile.open(str(output_path) + ".sources.tar.gz", "w:gz") as archive:
        for path in source_paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    provenance = {str(path.relative_to(ROOT)): sha256_file(path) for path in
                  [*source_paths, old_path, labels_path, manifest_path, *manifests]}
    provenance.update({str(path): sha256_file(path) for path in [
        ROOT / config["paths"][key] for key in
        ("events", "node_features", "edge_features", "checkpoint")]})
    rows = {"development": [], "holdout": []}
    for split, probes in (("development", [_probe(case["probe"]) for case in old["cases"]]),
                          ("holdout", selected)):
        for probe in probes:
            features = extract_features(frozen, data.events, probe)
            if split == "development":
                features["outcome"] = labels[probe.target.event_id]
            rows[split].append(features)
        print(json.dumps({"dataset": dataset, "features_complete": split,
                          "count": len(rows[split])}), flush=True)
    result = {"dataset": dataset, "protocol_sha256": sha256_file(PROTOCOL),
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(),
              "provenance": provenance, "selection_sha256": sha256_file(manifest_path),
              "elapsed_seconds": time.monotonic() - started, **rows}
    _save(output_path, result)


def design(rows, columns):
    values = np.asarray([[row["features"][name] for name in columns] for row in rows])
    return np.log1p(values)


def fit_ridge(rows, columns):
    x = design(rows, columns)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    x = (x - mean) / scale
    y = np.asarray([row["outcome"] for row in rows])
    center = float(y.mean())
    coefficients = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - center))
    return {"columns": columns, "mean": mean.tolist(), "scale": scale.tolist(),
            "coefficients": coefficients.tolist(), "intercept": center, "alpha": 1.0}


def predict(model, rows):
    x = (design(rows, model["columns"]) - model["mean"]) / model["scale"]
    return (x @ model["coefficients"] + model["intercept"]).tolist()


def lock_predictions():
    files = {dataset: BASE / f"results/{dataset}_history_prediction_features.json"
             for dataset in ("wikipedia", "reddit")}
    sources = {name: json.loads(path.read_text()) for name, path in files.items()}
    train = sources["wikipedia"]["development"]
    models = {"nonhistory": fit_ridge(train, ["edge", "time", "departing_attention"]),
              "with_history": fit_ridge(train, ["edge", "time", "departing_attention", "history"])}
    constant = float(np.median([row["outcome"] for row in train]))
    result = {"created_at": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha256_file(PROTOCOL), "models": models,
              "constant_prediction": constant,
              "feature_input_hashes": {name: sha256_file(path) for name, path in files.items()},
              "datasets": {}}
    for name, source in sources.items():
        old = source["development"]
        low, high = np.quantile([row["features"]["history"] for row in old], [1 / 3, 2 / 3])
        predictions = {key: predict(model, source["holdout"]) for key, model in models.items()}
        result["datasets"][name] = {"group_cutoffs": [float(low), float(high)], "cases": [
            {"target_event_id": row["probe"]["target"]["event_id"],
             "context_node": row["probe"]["context_node"], "features": row["features"],
             "group": "low" if row["features"]["history"] < low else (
                 "high" if row["features"]["history"] > high else "middle"),
             "predictions": {**{key: values[index] for key, values in predictions.items()},
                             "constant": constant}}
            for index, row in enumerate(source["holdout"])]}
    path = BASE / "results/tgat_history_prediction_lock.json"
    if path.exists():
        raise RuntimeError("Prediction lock already exists; do not overwrite")
    _save(path, result)


def outcome(frozen, probe):
    traces = {}
    root_samples = {}
    for name, timestamp in _condition_times(probe).items():
        finder = RetimedNeighborFinder(frozen.neighbor_finder, {probe.retimed_event_id: timestamp})
        traces[name] = trace_receptive_field(
            finder,
            probe.target, num_layers=frozen.num_layers, num_neighbors=frozen.num_neighbors)
        _, ids, _ = finder.get_temporal_neighbor(
            [probe.target.source, probe.target.destination], [probe.target.timestamp] * 2,
            frozen.num_neighbors)
        root_samples[name] = ids.tolist()
    outside, inside = (root_samples[name] for name in ("crossing_outside", "crossing_inside"))
    side = 0 if probe.root_side == "source" else 1
    if (set(inside[side]) - set(outside[side]) != {probe.retimed_event_id}
            or set(outside[side]) - set(inside[side]) != {probe.displaced_event_id}
            or outside[1 - side] != inside[1 - side]):
        raise RuntimeError("Crossing is not one local root swap")
    steps = np.diff(list(_condition_times(probe).values()))
    if not np.all(steps == steps[0]):
        raise RuntimeError("Retiming pair amplitudes differ")
    for left, right in (("outside_control", "crossing_outside"),
                        ("crossing_inside", "inside_control")):
        if (occurrence_keys(traces[left]) != occurrence_keys(traces[right])
                or len(traces[left]) != len(traces[right])):
            raise RuntimeError("A time control changed a structural path")
    fields = {name: {row.event_id for row in trace} for name, trace in traces.items()}
    boundary = {probe.retimed_event_id, probe.displaced_event_id}
    panel = sorted(set.union(*fields.values()) - boundary)
    retained = sorted((fields["crossing_outside"] & fields["crossing_inside"]) - boundary)
    if not panel:
        raise RuntimeError("Empty nonboundary readout")
    effects, baselines = {}, {}
    for name, timestamp in _condition_times(probe).items():
        baselines[name], values = deletion_profile(
            frozen, probe.target, frozen.neighbor_finder,
            {probe.retimed_event_id: timestamp}, panel, backfill=False)
        effects[name] = {str(key): value for key, value in values.items()}
    comparisons = {name: compare_profiles(effects[left], effects[right]) for name, left, right in (
        ("outside_control", "outside_control", "crossing_outside"),
        ("crossing", "crossing_outside", "crossing_inside"),
        ("inside_control", "crossing_inside", "inside_control"))}

    def contrasts(keys):
        distances, raw = {}, {}
        for name, left, right in (("outside_control", "outside_control", "crossing_outside"),
                                  ("crossing", "crossing_outside", "crossing_inside"),
                                  ("inside_control", "crossing_inside", "inside_control")):
            a = np.asarray([effects[left][str(key)] for key in keys])
            b = np.asarray([effects[right][str(key)] for key in keys])
            raw[name] = float(np.abs(a - b).sum())
            distances[name] = raw[name] / max(float(np.abs(a).sum() + np.abs(b).sum()), 1e-12)
        return {"nl1": distances, "raw_l1": raw,
                "excess": distances["crossing"] - max(distances["outside_control"],
                                                        distances["inside_control"]),
                "raw_l1_excess": raw["crossing"] - max(raw["outside_control"], raw["inside_control"])}
    return {"target_event_id": probe.target.event_id, "probe": probe.to_dict(),
            "panel_event_ids": panel, "intersection_retained_event_ids": retained,
            "receptive_field_event_ids": {name: sorted(value) for name, value in fields.items()},
            "root_sample_event_ids": root_samples, "retiming_steps": steps.tolist(),
            "baselines": baselines, "effects": effects, "comparisons": comparisons,
            "outcome": contrasts(panel), "intersection_retained": contrasts(retained),
            "minimum_profile_l1": min(sum(abs(value) for value in profile.values())
                                      for profile in effects.values())}


def evaluate(dataset, count, smoke):
    started = time.monotonic()
    lock_path = BASE / "results/tgat_history_prediction_lock.json"
    lock = json.loads(lock_path.read_text())
    features_path = BASE / f"results/{dataset}_history_prediction_features.json"
    if sha256_file(features_path) != lock["feature_input_hashes"][dataset]:
        raise RuntimeError("Features changed after prediction lock")
    source = json.loads(features_path.read_text())
    for path, digest in source["provenance"].items():
        if sha256_file(ROOT / path) != digest:
            raise RuntimeError(f"Inputs/source changed after feature freeze: {path}")
    _, _, frozen = _load(dataset)
    suffix = "smoke2" if smoke else "holdout100"
    output = BASE / f"results/{dataset}_history_prediction_{suffix}.json"
    result = {"dataset": dataset, "prediction_lock_sha256": sha256_file(lock_path),
              "protocol_sha256": sha256_file(PROTOCOL), "cases": []}
    for index, row in enumerate(source["holdout"][:count]):
        probe = _probe(row["probe"])
        case = outcome(frozen, probe)
        if abs(case["baselines"]["crossing_outside"] - row["outside_logit"]) > 1e-7:
            raise RuntimeError("Feature/outcome outside baseline mismatch")
        result["cases"].append(case)
        _save(str(output) + ".progress.json", {**result, "completed": index + 1})
        if (index + 1) % 10 == 0:
            print(json.dumps({"dataset": dataset, "completed_outcomes": index + 1,
                              "elapsed_seconds": time.monotonic() - started}), flush=True)
    if len(result["cases"]) != count:
        raise RuntimeError("Incomplete holdout")
    result["elapsed_seconds"] = time.monotonic() - started
    _save(output, result)


def rho(x, y):
    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return None
    return float(np.dot(a, b) / denominator)


def correlation_record(x, y, seed):
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    samples = []
    for indices in rng.integers(0, len(x), size=(10000, len(x))):
        value = rho(x[indices], y[indices])
        if value is not None:
            samples.append(value)
    return {"rho": rho(x, y), "bootstrap_95_interval": (
        np.quantile(samples, [0.025, 0.975]).tolist() if samples else None),
        "valid_bootstrap_count": len(samples)}


def mean_difference_record(values, seed):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return {"mean": float(values.mean()),
            "bootstrap_95_interval": np.quantile(boot, [0.025, 0.975]).tolist()}


def analyze():
    lock_path = BASE / "results/tgat_history_prediction_lock.json"
    lock = json.loads(lock_path.read_text())
    result = {"prediction_lock_sha256": sha256_file(lock_path), "datasets": {}}
    for dataset in ("wikipedia", "reddit"):
        feature_source = json.loads((BASE / f"results/{dataset}_history_prediction_features.json").read_text())
        actual_path = BASE / f"results/{dataset}_history_prediction_holdout100.json"
        actual = json.loads(actual_path.read_text())
        predictions = lock["datasets"][dataset]["cases"]
        cases = actual["cases"]
        if [row["target_event_id"] for row in predictions] != [row["target_event_id"] for row in cases]:
            raise RuntimeError("Prediction/outcome alignment failed")
        y = np.asarray([row["outcome"]["excess"] for row in cases])
        scores = {key: [row["features"][key] for row in predictions] for key in FEATURES}
        correlations = {key: correlation_record(value, y, SEED) for key, value in scores.items()}
        low = y[[row["group"] == "low" for row in predictions]]
        high = y[[row["group"] == "high" for row in predictions]]
        group = {"low_count": len(low), "high_count": len(high)}
        if len(low) and len(high):
            rng = np.random.default_rng(SEED)
            boot = np.median(rng.choice(high, (10000, len(high))), axis=1) - np.median(
                rng.choice(low, (10000, len(low))), axis=1)
            group.update({"low_median": float(np.median(low)), "high_median": float(np.median(high)),
                          "difference": float(np.median(high) - np.median(low)),
                          "bootstrap_95_interval": np.quantile(boot, [0.025, 0.975]).tolist()})
        errors = {name: np.abs(y - [row["predictions"][name] for row in predictions])
                  for name in ("nonhistory", "with_history", "constant")}
        record = {"case_count": len(cases), "correlations": correlations, "history_groups": group,
                  "mae": {name: float(value.mean()) for name, value in errors.items()},
                  "mae_improvement_with_history": mean_difference_record(
                      errors["nonhistory"] - errors["with_history"], SEED),
                  "raw_l1_history_correlation": correlation_record(scores["history"],
                      [row["outcome"]["raw_l1_excess"] for row in cases], SEED),
                  "intersection_retained_history_correlation": correlation_record(scores["history"],
                      [row["intersection_retained"]["excess"] for row in cases], SEED),
                  "minimum_profile_norm": min(row["minimum_profile_l1"] for row in cases),
                  "development_correlations": {key: rho(
                      [row["features"][key] for row in feature_source["development"]],
                      [row["outcome"] for row in feature_source["development"]]) for key in FEATURES},
                  "actual_sha256": sha256_file(actual_path)}
        primary = correlations["history"]
        record["gate_passed"] = bool(primary["rho"] is not None and primary["rho"] >= 0.30
            and primary["bootstrap_95_interval"][0] > 0
            and group.get("bootstrap_95_interval", [-1])[0] > 0)
        smoke = json.loads((BASE / f"results/{dataset}_history_prediction_smoke2.json").read_text())
        if smoke["cases"] != cases[:2]:
            raise RuntimeError("Smoke/full repeat failed")
        record["smoke_exact_repeat"] = True
        result["datasets"][dataset] = record
    result["replicated_predictive_candidate"] = all(row["gate_passed"] for row in result["datasets"].values())
    _save(BASE / "results/tgat_history_prediction_analysis.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "lock", "evaluate", "analyze"))
    parser.add_argument("--dataset", choices=("wikipedia", "reddit"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.dataset, args.count)
    elif args.stage == "lock":
        lock_predictions()
    elif args.stage == "evaluate":
        evaluate(args.dataset, args.count, args.smoke)
    else:
        analyze()


if __name__ == "__main__":
    main()
