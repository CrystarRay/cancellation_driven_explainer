"""Matched TGN replication of the TGAT sampling-boundary diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import tarfile
import time
from datetime import datetime, timezone

import numpy as np
import torch

from .data import load_config, load_dataset, resolve_path, target_from_id
from .dependency import compare_profiles, deletion_profile
from .experiment import _condition_times
from .model import sha256_file
from .overlay import RetimedNeighborFinder
from .probes import find_root_boundary_probe
from .summarize import distribution_record, proportion_record
from .tgn_batch_replay import _batch_boundary
from .tgn_replay import FrozenTGNReplay, memory_backup_max_error
from .trace import occurrence_keys, trace_receptive_field


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _trace(finder, target, replay):
    return trace_receptive_field(
        finder, target, num_layers=replay.model.num_layers,
        num_neighbors=replay.num_neighbors, recurse_source=False,
    )


def _trace_records(trace):
    return Counter(
        (row.query_node, row.cutoff, row.slot, row.neighbor_node,
         row.event_id, row.event_time)
        for row in trace
    )


class AuditedFinder(RetimedNeighborFinder):
    """Record real model samples and assert mask-after-K at every query context."""

    def __init__(self, base, shifted_timestamps=None, masked_event_ids=None):
        super().__init__(base, shifted_timestamps, masked_event_ids=masked_event_ids)
        self.records = Counter()
        self.checked_mask_contexts = 0

    def get_temporal_neighbor(self, src_idx_l, cut_time_l, num_neighbors=20,
                              edge_idx_preserve_list=None):
        result = super().get_temporal_neighbor(
            src_idx_l, cut_time_l, num_neighbors, edge_idx_preserve_list
        )
        nodes, events, times = result
        if self.masked_event_ids:
            reference = RetimedNeighborFinder(self.base, self.shifted_timestamps)
            natural = reference.get_temporal_neighbor(
                src_idx_l, cut_time_l, num_neighbors, edge_idx_preserve_list
            )
            for index in range(len(src_idx_l)):
                keep = (natural[1][index] != 0) & ~np.isin(
                    natural[1][index], sorted(self.masked_event_ids)
                )
                for actual, before in zip(result, natural):
                    expected = np.zeros(num_neighbors, dtype=before.dtype)
                    kept = before[index][keep]
                    expected[:len(kept)] = kept
                    if not np.array_equal(actual[index], expected):
                        raise RuntimeError("Mask-after-K/no-backfill identity failed")
                self.checked_mask_contexts += 1
        for index, (node, cutoff) in enumerate(zip(src_idx_l, cut_time_l)):
            for slot in np.flatnonzero(events[index]):
                self.records[(
                    int(node), float(cutoff), int(slot), int(nodes[index, slot]),
                    int(events[index, slot]), float(times[index, slot]),
                )] += 1
        return result


class FixedTGNQuery:
    """Evaluate the existing graph-attention encoder with one cached input state.

    Preserve the native three-row source/destination/dummy layout and decoder
    batch shape. The native API independently checks this path for every case.
    """

    def __init__(self, replay):
        self.replay = replay
        self.memory, self.last_update = replay.materialized_memory()
        self.checked_mask_contexts = 0

    def logit(self, target, *, neighbor_finder):
        if not isinstance(neighbor_finder, AuditedFinder):
            if neighbor_finder.removed_event_ids:
                raise ValueError("This experiment requires no-backfill masks")
            neighbor_finder = AuditedFinder(
                neighbor_finder.base, neighbor_finder.shifted_timestamps,
                neighbor_finder.masked_event_ids,
            )
        model = self.replay.model
        embedding = model.embedding_module
        previous = embedding.neighbor_finder
        embedding.neighbor_finder = neighbor_finder
        embedding.atten_weights_list = []
        try:
            with torch.no_grad():
                nodes = np.asarray([target.source, target.destination, 0], dtype=np.int64)
                timestamps = np.full(3, target.timestamp, dtype=np.float64)
                states = embedding.compute_embedding(
                    memory=self.memory, source_nodes=nodes, timestamps=timestamps,
                    n_layers=model.num_layers, n_neighbors=self.replay.num_neighbors,
                )
                score = model.affinity_score(
                    torch.cat([states[:1], states[:1]], dim=0),
                    torch.cat([states[1:2], states[2:3]], dim=0),
                ).squeeze(dim=0)
                value = float(score[0].cpu().item())
            if not np.isfinite(value):
                raise RuntimeError("Non-finite TGN boundary logit")
            self.checked_mask_contexts += neighbor_finder.checked_mask_contexts
            return value
        finally:
            embedding.neighbor_finder = previous


def _comparison(left, right):
    comparison = compare_profiles(left, right)
    comparison["raw_l1_change"] = sum(abs(left[key] - right[key]) for key in left)
    return comparison


def readout(effects, event_ids):
    subset = {
        name: {key: values[key] for key in event_ids}
        for name, values in effects.items()
    }
    comparisons = {
        "outside_control": _comparison(subset["outside_control"], subset["crossing_outside"]),
        "crossing": _comparison(subset["crossing_outside"], subset["crossing_inside"]),
        "inside_control": _comparison(subset["crossing_inside"], subset["inside_control"]),
    }
    return {
        "event_ids": sorted(event_ids), "event_count": len(event_ids),
        "profile_l1_norms": {
            name: sum(abs(value) for value in values.values())
            for name, values in subset.items()
        },
        "comparisons": comparisons,
        "dependency_excess": comparisons["crossing"]["normalized_l1"] - max(
            comparisons["outside_control"]["normalized_l1"],
            comparisons["inside_control"]["normalized_l1"],
        ),
        "raw_l1_excess": comparisons["crossing"]["raw_l1_change"] - max(
            comparisons["outside_control"]["raw_l1_change"],
            comparisons["inside_control"]["raw_l1_change"],
        ),
    }


def _unchanged_retained(traces, retained):
    signatures = []
    for name in ("crossing_outside", "crossing_inside"):
        groups = defaultdict(set)
        for row in traces[name]:
            groups[row.event_id].add((
                row.root_side, row.depth, row.path, row.query_node,
                row.slot, row.neighbor_node,
            ))
        signatures.append(groups)
    return {key for key in retained if signatures[0][key] == signatures[1][key]}


def run_case(replay, probe, tolerance):
    target = probe.target
    backup = replay.backup_memory()
    fixed = FixedTGNQuery(replay)
    state_before = fixed.memory.clone()
    last_update_before = fixed.last_update.clone()
    native_finder = AuditedFinder(replay.base_neighbor_finder)
    native_logit = replay.logit(target, neighbor_finder=native_finder)
    overlay = AuditedFinder(replay.base_neighbor_finder)
    cached_logit = fixed.logit(target, neighbor_finder=overlay)
    errors = {"noop_native_cached_logit": abs(native_logit - cached_logit)}
    if native_finder.records != overlay.records:
        raise RuntimeError("Native/overlay actual sampling records differ")
    if overlay.records != _trace_records(_trace(
        RetimedNeighborFinder(replay.base_neighbor_finder), target, replay
    )):
        raise RuntimeError("No-op TGN trace does not match actual model samples")

    conditions, traces = {}, {}
    for name, timestamp in _condition_times(probe).items():
        finder = AuditedFinder(replay.base_neighbor_finder, {probe.retimed_event_id: timestamp})
        logit = fixed.logit(target, neighbor_finder=finder)
        actual = finder.records.copy()
        trace = _trace(
            RetimedNeighborFinder(replay.base_neighbor_finder, {probe.retimed_event_id: timestamp}),
            target, replay,
        )
        if actual != _trace_records(trace):
            raise RuntimeError(f"Actual TGN trace mismatch: {name}")
        native = replay.logit(target, neighbor_finder=RetimedNeighborFinder(
            replay.base_neighbor_finder, {probe.retimed_event_id: timestamp}
        ))
        errors[f"native_cached_{name}"] = abs(native - logit)
        traces[name] = trace
        conditions[name] = {"retimed_timestamp": timestamp, "logit": logit,
                            "trace_event_count": len({row.event_id for row in trace}),
                            "trace_occurrence_count": len(trace)}
    for left, right in (("outside_control", "crossing_outside"),
                        ("crossing_inside", "inside_control")):
        if occurrence_keys(traces[left]) != occurrence_keys(traces[right]):
            raise RuntimeError(f"Control changed TGN membership/path: {left}")
    timestamps = list(_condition_times(probe).values())
    if len(set(np.diff(timestamps))) != 1:
        raise RuntimeError("Unequal float32 timestamp increments")

    panel = sorted({row.event_id for trace in traces.values() for row in trace})
    effects = {}
    for name, timestamp in _condition_times(probe).items():
        baseline, effects[name] = deletion_profile(
            fixed, target, replay.base_neighbor_finder,
            {probe.retimed_event_id: timestamp}, panel, backfill=False,
        )
        errors[f"profile_baseline_{name}"] = abs(baseline - conditions[name]["logit"])
        native_masked = replay.logit(target, neighbor_finder=RetimedNeighborFinder(
            replay.base_neighbor_finder, {probe.retimed_event_id: timestamp},
            masked_event_ids={panel[0]},
        ))
        errors[f"native_cached_mask_{name}"] = abs(
            native_masked - (baseline - effects[name][panel[0]])
        )
    boundary = {probe.retimed_event_id, probe.displaced_event_id}
    nonboundary = set(panel) - boundary
    retained = (
        {row.event_id for row in traces["crossing_outside"]}
        & {row.event_id for row in traces["crossing_inside"]}
    ) - boundary
    groups = {
        "full_panel": set(panel), "nonboundary": nonboundary,
        "strictly_retained": retained,
        "unchanged_retained": _unchanged_retained(traces, retained),
    }
    errors["complete_query_state_mutation"] = memory_backup_max_error(backup, replay.backup_memory())
    after_memory, after_last = replay.materialized_memory()
    errors["materialized_state_mutation"] = max(
        float(torch.max(torch.abs(after_memory - fixed.memory)).item()),
        float(torch.max(torch.abs(after_last - fixed.last_update)).item()),
        float(torch.max(torch.abs(state_before - fixed.memory)).item()),
        float(torch.max(torch.abs(last_update_before - fixed.last_update)).item()),
    )
    if any(not np.isfinite(value) or value > tolerance for value in errors.values()):
        raise RuntimeError(f"TGN boundary identity gate failed: {errors}")
    return {
        "probe": probe.to_dict(), "identity_errors": errors,
        "actual_trace_verified_conditions": 4,
        "mask_context_checks": fixed.checked_mask_contexts,
        "conditions": conditions,
        "logit_changes": {
            name: abs(conditions[right]["logit"] - conditions[left]["logit"])
            for name, left, right in (
                ("outside_control", "outside_control", "crossing_outside"),
                ("crossing", "crossing_outside", "crossing_inside"),
                ("inside_control", "crossing_inside", "inside_control"),
            )
        },
        "effects": {name: {str(key): value for key, value in values.items()}
                    for name, values in effects.items()},
        "readouts": {name: readout(effects, keys) for name, keys in groups.items()},
    }


def summarize(cases, seed):
    result = {}
    for name in ("full_panel", "nonboundary", "strictly_retained", "unchanged_retained"):
        values = [case["readouts"][name] for case in cases]
        excess = [value["dependency_excess"] for value in values]
        result[name] = {
            "dependency_excess": distribution_record(excess, seed),
            "positive_excess": proportion_record(sum(value > 0 for value in excess), len(cases)),
            "excess_at_least_0_1": proportion_record(sum(value >= 0.1 for value in excess), len(cases)),
            "raw_l1_excess": distribution_record([value["raw_l1_excess"] for value in values], seed),
            "empty_panel_count": sum(value["event_count"] == 0 for value in values),
        }
    primary = result["nonboundary"]
    signal = (primary["dependency_excess"]["median_bootstrap_95_interval"][0] > 0
              and primary["positive_excess"]["proportion"] >= 0.60)
    result["primary_gate"] = {
        "readout": "nonboundary", "signal_pass": signal,
        "median_at_least_0_1": primary["dependency_excess"]["median"] >= 0.10,
        "passed": signal and primary["dependency_excess"]["median"] >= 0.10,
    }
    result["case_count"] = len(cases)
    result["maximum_identity_error"] = max(
        value for case in cases for value in case["identity_errors"].values()
    )
    return result


def _provenance(root, config, replay):
    files = set((root / "src/sampling_cliff").glob("*.py"))
    files.add(Path(config["_config_path"]))
    files.add(resolve_path(config["pilot"]["preregistration"], root))
    files.add(resolve_path(config["pilot"]["selection_manifest"], root))
    for name in ("events", "node_features", "edge_features", "checkpoint"):
        files.add(resolve_path(config["paths"][name], root))
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename and ("/tgnnexplainer/" in filename or "/vendor/qiea/" in filename):
            path = Path(filename)
            if path.is_file():
                files.add(path.resolve())
    hashes = {str(path.resolve()): sha256_file(path) for path in sorted(files)}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"file_sha256": hashes, "fingerprint": fingerprint,
            "checkpoint_sha256": replay.checkpoint_sha256}


def _anchor(replay, boundary, provenance, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"{provenance['fingerprint']}_{boundary}"
    state_path = cache_dir / f"{name}.pt"
    metadata_path = cache_dir / f"{name}.json"
    if metadata_path.is_file() and state_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata["state_sha256"] != sha256_file(state_path):
            raise RuntimeError("Baseline snapshot cache hash mismatch")
        replay.restore_memory(torch.load(state_path, weights_only=True, map_location=replay.device))
        return {**metadata, "cache_hit": True}
    print(f"Preparing baseline query-state anchor before event {boundary}", flush=True)
    replay.replay_until(boundary, neighbor_finder=replay.base_neighbor_finder)
    memory, last_update, messages = replay.backup_memory()
    snapshot = memory, last_update, {int(key): value for key, value in messages.items()}
    temporary = state_path.with_suffix(".tmp")
    torch.save(snapshot, temporary)
    temporary.replace(state_path)
    metadata = {"boundary_event_id": boundary, "fingerprint": provenance["fingerprint"],
                "state_sha256": sha256_file(state_path), "cache_hit": False}
    _write_json(metadata_path, metadata)
    return metadata


def run(config_path, output_path, count=None):
    started = time.monotonic()
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["pilot"]["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    data = load_dataset(config, root)
    manifest_path = resolve_path(config["pilot"]["selection_manifest"], root)
    manifest = json.loads(manifest_path.read_text())
    if manifest["selected_count"] != config["pilot"]["target_count"]:
        raise RuntimeError("Frozen selection count mismatch")
    replay = FrozenTGNReplay(data, config, root)
    probes = []
    for row in manifest["selected"]:
        probe = find_root_boundary_probe(
            replay.base_neighbor_finder, target_from_id(data.events, row["target_event_id"]),
            replay.num_neighbors, events=data.events, root_sides=(row["root_side"],),
        )
        if probe is None or any(getattr(probe, key) != row[key] for key in (
            "context_node", "retimed_event_id", "displaced_event_id", "root_side"
        )):
            raise RuntimeError(f"Frozen boundary probe does not recompute: {row}")
        probes.append(probe)
    if count is not None and not 1 <= count <= len(probes):
        raise ValueError("Invalid requested frozen prefix count")
    provenance = _provenance(root, config, replay)
    archive_path = Path(str(output_path) + ".sources.tar.gz")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for filename in provenance["file_sha256"]:
            path = Path(filename)
            if path.suffix in {".py", ".yaml", ".md", ".json"}:
                archive.add(path, arcname=str(path).lstrip("/"))
    provenance["source_archive"] = str(archive_path.resolve())
    provenance["source_archive_sha256"] = sha256_file(archive_path)
    anchor_boundary = min(_batch_boundary(probe.target.event_id, replay.batch_size) for probe in probes)
    anchor = _anchor(replay, anchor_boundary, provenance, root / ".tgn_boundary_cache")
    chosen = probes if count is None else probes[:count]
    current_boundary = anchor_boundary
    boundary_state = replay.backup_memory()
    cases = []
    for probe in sorted(chosen, key=lambda item: item.target.event_id):
        boundary = _batch_boundary(probe.target.event_id, replay.batch_size)
        replay.restore_memory(boundary_state)
        replay.replay_range(current_boundary, boundary, neighbor_finder=replay.base_neighbor_finder)
        boundary_state = replay.backup_memory()
        current_boundary = boundary
        replay.replay_range(boundary, probe.target.event_id, neighbor_finder=replay.base_neighbor_finder)
        case = run_case(replay, probe, float(config["pilot"]["identity_tolerance"]))
        case["selection_rank"] = probes.index(probe) + 1
        cases.append(case)
        _write_json(str(output_path) + ".progress.json", {"completed": len(cases),
                    "requested": len(chosen), "cases": cases})
        print(f"Completed {len(cases)}/{len(chosen)} target={probe.target.event_id} "
              f"rank={case['selection_rank']}", flush=True)
    cases.sort(key=lambda case: case["selection_rank"])
    result = {
        "status": "tgn_sampling_boundary_replication",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Wikipedia frozen TGN; fixed query state; no memory-interference endpoints",
        "config": config["_config_path"], "seed": seed,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "elapsed_seconds": time.monotonic() - started},
        "provenance": provenance, "baseline_anchor": anchor,
        "selection_manifest": manifest, "selected_prefix_count": len(chosen),
        "deletion_semantics": "mask-after-recent-K-no-backfill",
        "effect_sign": "baseline_logit-minus-masked_logit",
        "trace_semantics": "TGN-neighbor-recursion-without-source-self-recursion",
        "summary": summarize(cases, seed), "cases": cases,
    }
    _write_json(output_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    result = run(args.config, args.output, args.count)
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
