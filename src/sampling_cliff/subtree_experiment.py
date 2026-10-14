from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .candidate_subtree import run_with_candidate_subtree
from .component_patching import _finder, _probe, _recovery
from .data import load_config, load_dataset
from .dependency import compare_profiles
from .model import FrozenTGAT
from .summarize import distribution_record


PATCHES = {
    "raw_candidate_node": frozenset({"raw_node"}),
    "lower_edge_features": frozenset({"history_edge_features"}),
    "lower_time_encodings": frozenset({"history_time_encodings"}),
    "lower_edge_and_time": frozenset(
        {"history_edge_features", "history_time_encodings"}
    ),
    "lower_edge_time_and_mask": frozenset(
        {"history_edge_features", "history_time_encodings", "history_mask"}
    ),
    "lower_history_bundle": frozenset({"history_bundle"}),
    "full_subtree_inputs": frozenset({"raw_node", "history_bundle"}),
}


def _trace(frozen, probe, finder, focal_event_id, donor=None, components=frozenset()):
    return run_with_candidate_subtree(
        frozen,
        probe.target,
        neighbor_finder=finder,
        side=probe.root_side,
        focal_event_id=focal_event_id,
        donor=donor,
        components=components,
    )


def _max_error(left, right):
    return float((left - right).abs().max().item())


def run_case(frozen, case, reference_case, patches=None):
    patches = PATCHES if patches is None else patches
    probe = _probe(case["probe"])
    outside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_outside_time
    )
    inside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_inside_time
    )
    outside = _trace(
        frozen, probe, outside_finder, probe.displaced_event_id
    )
    inside = _trace(frozen, probe, inside_finder, probe.retimed_event_id)
    ordinary_outside = frozen.logit(probe.target, neighbor_finder=outside_finder)
    ordinary_inside = frozen.logit(probe.target, neighbor_finder=inside_finder)
    trace_error = max(
        abs(outside.logit - ordinary_outside), abs(inside.logit - ordinary_inside)
    )
    self_patch = _trace(
        frozen,
        probe,
        inside_finder,
        probe.retimed_event_id,
        donor=inside.state,
        components=PATCHES["full_subtree_inputs"],
    )
    self_patch_error = abs(self_patch.logit - inside.logit)
    baselines = {
        name: _trace(
            frozen,
            probe,
            inside_finder,
            probe.retimed_event_id,
            donor=outside.state,
            components=components,
        )
        for name, components in patches.items()
    }
    full_local_errors = [
        _max_error(baselines["full_subtree_inputs"].state.local, outside.state.local)
    ]
    tolerance = 1e-6
    reference_patch = reference_case["patches"]["neighbor_subtree_representation"]
    reference_logit_error = abs(
        baselines["full_subtree_inputs"].logit
        - reference_patch["patched_inside_logit"]
    )
    if max(trace_error, self_patch_error, reference_logit_error) > tolerance:
        raise RuntimeError(
            f"Subtree identity/reference gate failed for target {probe.target.event_id}: "
            f"trace={trace_error}, self={self_patch_error}, "
            f"reference={reference_logit_error}"
        )

    boundary = {probe.retimed_event_id, probe.displaced_event_id}
    panel = [
        int(event_id)
        for event_id in case["dependency_profile"]["event_ids"]
        if int(event_id) not in boundary
    ]
    outside_effects = {}
    inside_effects = {}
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
        outside_deleted = _trace(
            frozen, probe, outside_deleted_finder, probe.displaced_event_id
        )
        inside_deleted = _trace(
            frozen, probe, inside_deleted_finder, probe.retimed_event_id
        )
        outside_effects[event_id] = outside.logit - outside_deleted.logit
        inside_effects[event_id] = inside.logit - inside_deleted.logit
        for name, components in patches.items():
            patched_deleted = _trace(
                frozen,
                probe,
                inside_deleted_finder,
                probe.retimed_event_id,
                donor=outside_deleted.state,
                components=components,
            )
            patched_effects[name][event_id] = (
                baselines[name].logit - patched_deleted.logit
            )
            if name == "full_subtree_inputs":
                full_local_errors.append(
                    _max_error(patched_deleted.state.local, outside_deleted.state.local)
                )

    full_reference_effects = {
        int(key): float(value)
        for key, value in reference_patch["effects"].items()
    }
    full_profile_error = max(
        abs(patched_effects["full_subtree_inputs"][event_id] - full_reference_effects[event_id])
        for event_id in panel
    )
    full_local_error = max(full_local_errors)
    if max(full_profile_error, full_local_error) > tolerance:
        raise RuntimeError(
            f"Full-subtree reconstruction gate failed for target {probe.target.event_id}: "
            f"profile={full_profile_error}, local={full_local_error}"
        )

    original = compare_profiles(outside_effects, inside_effects)
    original_distance = original["normalized_l1"]
    rows = {}
    for name in patches:
        comparison = compare_profiles(outside_effects, patched_effects[name])
        patched_distance = comparison["normalized_l1"]
        rows[name] = {
            "patched_inside_logit": baselines[name].logit,
            "dependency_profile": comparison,
            "dependency_distance_absolute_reduction": float(
                original_distance - patched_distance
            ),
            "dependency_distance_recovery": _recovery(
                original_distance, patched_distance
            ),
            "effects": {
                str(key): value for key, value in patched_effects[name].items()
            },
        }
    return {
        "target_event_id": probe.target.event_id,
        "root_side": probe.root_side,
        "panel_event_ids": panel,
        "identity_gates": {
            "trace_max_absolute_logit_error": trace_error,
            "self_patch_absolute_logit_error": self_patch_error,
            "full_vs_top_representation_logit_error": reference_logit_error,
            "full_vs_top_representation_profile_max_error": full_profile_error,
            "full_local_reconstruction_max_error": full_local_error,
            "lower_layer_call_count": outside.lower_layer_call_count,
            "tolerance": tolerance,
            "passed": True,
        },
        "outside_logit": outside.logit,
        "inside_logit": inside.logit,
        "absolute_prediction_change": abs(inside.logit - outside.logit),
        "original_dependency_profile": original,
        "patches": rows,
    }


def run(config_path, input_path, reference_path, count, patch_names=None):
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    source = json.loads(Path(input_path).read_text(encoding="utf-8"))
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    reference_by_target = {
        row["target_event_id"]: row for row in reference["cases"]
    }
    if patch_names is None:
        patches = PATCHES
    else:
        unknown = set(patch_names) - set(PATCHES)
        if unknown:
            raise ValueError(f"Unknown subtree patch names: {sorted(unknown)}")
        selected_names = list(dict.fromkeys(patch_names + ["full_subtree_inputs"]))
        patches = {name: PATCHES[name] for name in selected_names}
    cases = [
        run_case(
            frozen,
            case,
            reference_by_target[case["probe"]["target"]["event_id"]],
            patches,
        )
        for case in source["cases"][:count]
    ]
    node_features_all_zero = not bool(np.any(data.node_features))
    edge_time_mask_equivalence_error = max(
        max(
            abs(
                case["patches"]["lower_edge_time_and_mask"]["effects"][str(event_id)]
                - case["patches"]["full_subtree_inputs"]["effects"][str(event_id)]
            )
            for event_id in case["panel_event_ids"]
        )
        for case in cases
    )
    if node_features_all_zero and edge_time_mask_equivalence_error > 1e-6:
        raise RuntimeError(
            "Edge+time+mask should reconstruct the full lower history bundle "
            f"when node features are all zero; max error={edge_time_mask_equivalence_error}"
        )
    seed = int(config["seed"])
    summary = {}
    for offset, name in enumerate(patches):
        reductions = [
            case["patches"][name]["dependency_distance_absolute_reduction"]
            for case in cases
        ]
        recoveries = [
            case["patches"][name]["dependency_distance_recovery"]
            for case in cases
            if case["patches"][name]["dependency_distance_recovery"] is not None
        ]
        summary[name] = {
            "dependency_distance_absolute_reduction": distribution_record(
                reductions, seed + offset
            ),
            "dependency_distance_recovery": distribution_record(
                recoveries, seed + 100 + offset
            ),
            "positive_reduction_count": sum(value > 0 for value in reductions),
            "case_count": len(cases),
        }
    return {
        "status": "candidate_subtree_internal_patching",
        "scope": (
            "two-layer TGAT candidate-subtree mediation at the probe root; "
            "fixed-window deletion, not chronological replay"
        ),
        "case_count": len(cases),
        "patch_names": list(patches),
        "node_features_all_zero": node_features_all_zero,
        "edge_time_mask_vs_full_bundle_profile_max_error": (
            edge_time_mask_equivalence_error
        ),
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
    parser.add_argument("--reference", required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--output", required=True)
    parser.add_argument("--patches", nargs="+", choices=sorted(PATCHES))
    args = parser.parse_args()
    result = run(args.config, args.input, args.reference, args.count, args.patches)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"status": result["status"], "output": str(destination.resolve())}))


if __name__ == "__main__":
    main()
