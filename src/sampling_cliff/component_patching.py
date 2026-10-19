from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_config, load_dataset
from .dependency import compare_profiles
from .model import FrozenTGAT
from .overlay import RetimedNeighborFinder
from .root_attention import run_with_root_attention
from .schemas import BoundaryProbe, TargetEvent
from .summarize import distribution_record


PATCHES = {
    "neighbor_subtree_representation": frozenset({"neighbor_representation"}),
    "raw_edge_feature": frozenset({"edge_feature"}),
    "content": frozenset({"neighbor_representation", "edge_feature"}),
    "root_lag_time": frozenset({"time_encoding"}),
    "content_and_time": frozenset(
        {"neighbor_representation", "edge_feature", "time_encoding"}
    ),
    "root_query": frozenset({"root_query"}),
    "attention_weights": frozenset({"attention_weights"}),
    "candidate_content_time_and_root_query": frozenset(
        {"neighbor_representation", "edge_feature", "time_encoding", "root_query"}
    ),
}


def _finder(base, probe, timestamp, masked_event_id=None):
    return RetimedNeighborFinder(
        base,
        {probe.retimed_event_id: timestamp},
        masked_event_ids=set() if masked_event_id is None else {masked_event_id},
    )


def _attention_distance(left, right):
    a = left.detach().cpu().numpy().reshape(-1)
    b = right.detach().cpu().numpy().reshape(-1)
    return float(np.abs(a - b).sum() / max(np.abs(a).sum() + np.abs(b).sum(), 1e-12))


def _recovery(original_distance, patched_distance):
    if original_distance <= 1e-12:
        return None
    return float(1.0 - patched_distance / original_distance)


def _probe(stored):
    target = TargetEvent(**stored["target"])
    return BoundaryProbe(
        target=target,
        **{key: value for key, value in stored.items() if key != "target"},
    )


def _patch_run(frozen, probe, finder, donor, components):
    return run_with_root_attention(
        frozen,
        probe.target,
        neighbor_finder=finder,
        side=probe.root_side,
        donor=donor,
        donor_event_id=probe.displaced_event_id,
        recipient_event_id=probe.retimed_event_id,
        components=components,
    )


def run_case(frozen, case, patches=None):
    patches = PATCHES if patches is None else patches
    probe = _probe(case["probe"])
    outside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_outside_time
    )
    inside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_inside_time
    )
    outside = run_with_root_attention(
        frozen,
        probe.target,
        neighbor_finder=outside_finder,
        side=probe.root_side,
    )
    inside = run_with_root_attention(
        frozen,
        probe.target,
        neighbor_finder=inside_finder,
        side=probe.root_side,
    )
    outside_ids = {int(value) for value in outside.state.event_ids[0] if value != 0}
    inside_ids = {int(value) for value in inside.state.event_ids[0] if value != 0}
    expected_inside = (outside_ids - {probe.displaced_event_id}) | {
        probe.retimed_event_id
    }
    if inside_ids != expected_inside:
        raise RuntimeError(
            f"Root-window admission gate failed for target {probe.target.event_id}: "
            f"outside={sorted(outside_ids)}, inside={sorted(inside_ids)}"
        )

    # Identity gate 1: tracing alone must agree with the ordinary frozen path.
    ordinary_outside = frozen.logit(probe.target, neighbor_finder=outside_finder)
    ordinary_inside = frozen.logit(probe.target, neighbor_finder=inside_finder)
    trace_identity_error = max(
        abs(outside.logit - ordinary_outside), abs(inside.logit - ordinary_inside)
    )

    # Identity gate 2: replacing an event's tensors with their own clones must
    # be exactly inert. This also exercises all four patch branches.
    self_patch = run_with_root_attention(
        frozen,
        probe.target,
        neighbor_finder=inside_finder,
        side=probe.root_side,
        donor=inside.state,
        donor_event_id=probe.retimed_event_id,
        recipient_event_id=probe.retimed_event_id,
        components=(
            PATCHES["candidate_content_time_and_root_query"]
            | frozenset({"attention_weights"})
            | frozenset(component for group in patches.values() for component in group)
        ),
    )
    self_patch_identity_error = abs(self_patch.logit - inside.logit)
    tolerance = 1e-7
    if trace_identity_error > tolerance or self_patch_identity_error > tolerance:
        raise RuntimeError(
            f"Identity gate failed for target {probe.target.event_id}: "
            f"trace={trace_identity_error}, self_patch={self_patch_identity_error}"
        )

    boundary = {probe.retimed_event_id, probe.displaced_event_id}
    panel = [
        int(event_id)
        for event_id in case["dependency_profile"]["event_ids"]
        if int(event_id) not in boundary
    ]
    outside_effects = {}
    inside_effects = {}
    patched_baselines = {
        name: _patch_run(frozen, probe, inside_finder, outside.state, components)
        for name, components in patches.items()
    }
    patched_effects = {name: {} for name in patches}

    for event_id in panel:
        outside_deleted_finder = _finder(
            frozen.neighbor_finder,
            probe,
            probe.crossing_outside_time,
            masked_event_id=event_id,
        )
        inside_deleted_finder = _finder(
            frozen.neighbor_finder,
            probe,
            probe.crossing_inside_time,
            masked_event_id=event_id,
        )
        outside_deleted = run_with_root_attention(
            frozen,
            probe.target,
            neighbor_finder=outside_deleted_finder,
            side=probe.root_side,
        )
        inside_deleted = run_with_root_attention(
            frozen,
            probe.target,
            neighbor_finder=inside_deleted_finder,
            side=probe.root_side,
        )
        outside_effects[event_id] = outside.logit - outside_deleted.logit
        inside_effects[event_id] = inside.logit - inside_deleted.logit
        for name, components in patches.items():
            patched_deleted = _patch_run(
                frozen, probe, inside_deleted_finder, outside_deleted.state, components
            )
            patched_effects[name][event_id] = (
                patched_baselines[name].logit - patched_deleted.logit
            )

    original_comparison = compare_profiles(outside_effects, inside_effects)
    original_distance = original_comparison["normalized_l1"]
    patch_rows = {}
    for name in patches:
        comparison = compare_profiles(outside_effects, patched_effects[name])
        patched_distance = comparison["normalized_l1"]
        attention_distance = _attention_distance(
            outside.state.attention, patched_baselines[name].state.attention
        )
        patch_rows[name] = {
            "patched_inside_logit": patched_baselines[name].logit,
            "outside_logit_absolute_error": abs(
                patched_baselines[name].logit - outside.logit
            ),
            "dependency_profile": comparison,
            "dependency_distance_recovery": _recovery(
                original_distance, patched_distance
            ),
            "dependency_distance_absolute_reduction": float(
                original_distance - patched_distance
            ),
            "attention_distance_from_outside": attention_distance,
            "effects": {str(key): value for key, value in patched_effects[name].items()},
        }

    return {
        "target_event_id": probe.target.event_id,
        "root_side": probe.root_side,
        "retimed_event_id": probe.retimed_event_id,
        "displaced_event_id": probe.displaced_event_id,
        "panel_event_ids": panel,
        "identity_gates": {
            "trace_max_absolute_logit_error": trace_identity_error,
            "self_patch_absolute_logit_error": self_patch_identity_error,
            "top_layer_call_count": outside.top_layer_call_count,
            "self_patch_count": self_patch.patch_count,
            "tolerance": tolerance,
            "passed": True,
        },
        "outside_logit": outside.logit,
        "inside_logit": inside.logit,
        "absolute_prediction_change": abs(inside.logit - outside.logit),
        "original_attention_distance": _attention_distance(
            outside.state.attention, inside.state.attention
        ),
        "original_dependency_profile": original_comparison,
        "outside_effects": {str(key): value for key, value in outside_effects.items()},
        "inside_effects": {str(key): value for key, value in inside_effects.items()},
        "patches": patch_rows,
    }


def _finite(values):
    return [float(value) for value in values if value is not None and np.isfinite(value)]


def run(config_path, input_path, count, patch_names=None):
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    source = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if patch_names is None:
        patches = PATCHES
    else:
        unknown = set(patch_names) - set(PATCHES)
        if unknown:
            raise ValueError(f"Unknown patch names: {sorted(unknown)}")
        patches = {name: PATCHES[name] for name in patch_names}
    cases = [run_case(frozen, case, patches) for case in source["cases"][:count]]
    seed = int(config["seed"])
    summary = {}
    for offset, name in enumerate(patches):
        recoveries = _finite(
            case["patches"][name]["dependency_distance_recovery"] for case in cases
        )
        summary[name] = {
            "dependency_distance_recovery": distribution_record(
                recoveries, seed + offset
            ),
            "dependency_distance_absolute_reduction": distribution_record(
                [
                    case["patches"][name]["dependency_distance_absolute_reduction"]
                    for case in cases
                ],
                seed + 100 + offset,
            ),
            "positive_recovery_count": sum(value > 0 for value in recoveries),
            "case_count": len(recoveries),
        }
    return {
        "status": "root_attention_component_patching_smoke",
        "scope": (
            "top-layer root-attention input mediation; not full recursive-path "
            "mediation and not chronological replay"
        ),
        "deletion_semantics": "mask-after-recent-k-without-backfill",
        "case_count": len(cases),
        "patch_names": list(patches),
        "all_identity_gates_passed": all(
            case["identity_gates"]["passed"] for case in cases
        ),
        "summary": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--output", required=True)
    parser.add_argument("--patches", nargs="+", choices=sorted(PATCHES))
    args = parser.parse_args()
    result = run(args.config, args.input, args.count, args.patches)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(
        json.dumps(
            {"status": result["status"], "output": str(destination.resolve())}
        )
    )


if __name__ == "__main__":
    main()
