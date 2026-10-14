from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .candidate_subtree import CandidateSubtreeState, run_with_candidate_subtree
from .component_patching import _finder, _probe, _recovery
from .data import load_config, load_dataset
from .dependency import compare_profiles
from .model import FrozenTGAT
from .summarize import distribution_record


FACTORIAL_COMPONENTS = {
    "recipient_edge_recipient_time": frozenset(),
    "donor_edge_recipient_time": frozenset({"history_edge_features"}),
    "recipient_edge_donor_time": frozenset({"history_time_encodings"}),
    "donor_edge_donor_time": frozenset(
        {"history_edge_features", "history_time_encodings"}
    ),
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


def _valid_count(state: CandidateSubtreeState) -> int:
    return int((~state.mask.bool()).sum().item())


def _full_history(state: CandidateSubtreeState) -> bool:
    return _valid_count(state) == int(state.mask.numel())


def _tensor_error(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        return float("inf")
    if left.numel() == 0:
        return 0.0
    if left.dtype == torch.bool or right.dtype == torch.bool:
        return 0.0 if torch.equal(left, right) else 1.0
    return float((left - right).abs().max().item())


def _packet_error(left: CandidateSubtreeState, right: CandidateSubtreeState) -> float:
    return max(
        _tensor_error(left.seq, right.seq),
        _tensor_error(left.seq_t, right.seq_t),
        _tensor_error(left.seq_e, right.seq_e),
        _tensor_error(left.mask, right.mask),
    )


def _permuted_state(
    state: CandidateSubtreeState,
    permutation,
    *,
    fields: frozenset[str],
) -> CandidateSubtreeState:
    """Return a synthetic donor with selected token-aligned fields permuted."""

    allowed = frozenset({"sequence", "time", "edge", "mask"})
    unknown = fields - allowed
    if unknown:
        raise ValueError(f"Unknown permutation fields: {sorted(unknown)}")
    order = torch.as_tensor(permutation, dtype=torch.long)
    width = int(state.mask.numel())
    if order.ndim != 1 or len(order) != width:
        raise ValueError(f"Permutation must have length {width}")
    if sorted(order.tolist()) != list(range(width)):
        raise ValueError("Permutation must contain every slot exactly once")

    changes = {}
    if "sequence" in fields:
        changes["seq"] = state.seq.index_select(0, order)
    if "time" in fields:
        changes["seq_t"] = state.seq_t.index_select(0, order)
    if "edge" in fields:
        changes["seq_e"] = state.seq_e.index_select(0, order)
    if "mask" in fields:
        changes["mask"] = state.mask.index_select(0, order)
    return replace(state, **changes)


def _inverse_permutation(permutation) -> np.ndarray:
    order = np.asarray(permutation, dtype=np.int64)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order), dtype=np.int64)
    return inverse


def _factorial_interaction(rr: float, dr: float, rd: float, dd: float) -> float:
    return float(dd - dr - rd + rr)


def _permutations(width: int, seed: int):
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(width)
    if np.array_equal(random_order, np.arange(width)):
        random_order = np.roll(random_order, 1)
    return {
        "reverse": np.arange(width - 1, -1, -1, dtype=np.int64),
        "cyclic_shift": np.roll(np.arange(width, dtype=np.int64), 1),
        "seeded_random": random_order,
    }


def _run_factorial(frozen, probe, finder, recipient, donor):
    runs = {"recipient_edge_recipient_time": recipient}
    for name, components in FACTORIAL_COMPONENTS.items():
        if not components:
            continue
        runs[name] = _trace(
            frozen,
            probe,
            finder,
            probe.retimed_event_id,
            donor=donor.state,
            components=components,
        )
    return runs


def _run_permutation(frozen, probe, finder, recipient, permutation):
    inverse = _inverse_permutation(permutation)
    joint_donor = _permuted_state(
        recipient.state,
        permutation,
        fields=frozenset({"sequence", "time", "edge", "mask"}),
    )
    edge_donor = _permuted_state(
        recipient.state, permutation, fields=frozenset({"edge"})
    )
    inverse_time_donor = _permuted_state(
        recipient.state, inverse, fields=frozenset({"time"})
    )
    joint = _trace(
        frozen,
        probe,
        finder,
        probe.retimed_event_id,
        donor=joint_donor,
        components=frozenset({"history_bundle"}),
    )
    edge = _trace(
        frozen,
        probe,
        finder,
        probe.retimed_event_id,
        donor=edge_donor,
        components=frozenset({"history_edge_features"}),
    )
    inverse_time = _trace(
        frozen,
        probe,
        finder,
        probe.retimed_event_id,
        donor=inverse_time_donor,
        components=frozenset({"history_time_encodings"}),
    )
    return joint, edge, inverse_time


def run_case(
    frozen,
    stored_case,
    seed: int,
    tolerance: float = 1e-5,
    preregistered_tolerance: float = 2e-6,
):
    probe = _probe(stored_case["probe"])
    outside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_outside_time
    )
    inside_finder = _finder(
        frozen.neighbor_finder, probe, probe.crossing_inside_time
    )
    outside = _trace(frozen, probe, outside_finder, probe.displaced_event_id)
    inside = _trace(frozen, probe, inside_finder, probe.retimed_event_id)

    outside_count = _valid_count(outside.state)
    inside_count = _valid_count(inside.state)
    eligible = (
        outside_count == inside_count
        and _full_history(outside.state)
        and _full_history(inside.state)
    )
    if not eligible:
        return {
            "target_event_id": probe.target.event_id,
            "eligible": False,
            "reason": "outside and inside candidate histories must both be full-K",
            "outside_valid_count": outside_count,
            "inside_valid_count": inside_count,
        }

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
        components=frozenset({"history_bundle", "raw_node"}),
    )
    self_patch_error = abs(self_patch.logit - inside.logit)

    factorial = _run_factorial(frozen, probe, inside_finder, inside, outside)
    reconstruction_applicable = (
        _tensor_error(outside.state.src, inside.state.src) <= tolerance
        and _tensor_error(outside.state.seq, inside.state.seq) <= tolerance
        and _tensor_error(outside.state.mask, inside.state.mask) <= tolerance
    )
    reconstruction_error = None
    if reconstruction_applicable:
        reconstruction_error = _tensor_error(
            factorial["donor_edge_donor_time"].state.local, outside.state.local
        )

    permutations = _permutations(frozen.num_neighbors, seed + probe.target.event_id)
    permutation_runs = {}
    maximum_joint_error = 0.0
    maximum_inverse_pair_error = 0.0
    for name, permutation in permutations.items():
        joint, edge, inverse_time = _run_permutation(
            frozen, probe, inside_finder, inside, permutation
        )
        joint_error = max(
            abs(joint.logit - inside.logit),
            _tensor_error(joint.state.local, inside.state.local),
        )
        inverse_pair_error = max(
            abs(edge.logit - inverse_time.logit),
            _tensor_error(edge.state.local, inverse_time.state.local),
        )
        maximum_joint_error = max(maximum_joint_error, joint_error)
        maximum_inverse_pair_error = max(
            maximum_inverse_pair_error, inverse_pair_error
        )
        permutation_runs[name] = {
            "permutation": permutation.tolist(),
            "joint_permutation_identity_error": joint_error,
            "edge_vs_inverse_time_equivalence_error": inverse_pair_error,
            "edge_permutation_logit": edge.logit,
            "absolute_edge_permutation_logit_change": abs(edge.logit - inside.logit),
        }

    boundary = {probe.retimed_event_id, probe.displaced_event_id}
    lower_events = {
        int(value)
        for value in np.concatenate(
            [outside.state.lower_event_ids.ravel(), inside.state.lower_event_ids.ravel()]
        )
        if value != 0
    }
    panel = [
        int(event_id)
        for event_id in stored_case["dependency_profile"]["event_ids"]
        if int(event_id) not in boundary and int(event_id) not in lower_events
    ]

    outside_effects = {}
    condition_effects = {name: {} for name in FACTORIAL_COMPONENTS}
    mismatch_baselines = {}
    mismatch_effects = {}
    inverse_time_effects = {}
    for name, permutation in permutations.items():
        _, edge_baseline, inverse_time_baseline = _run_permutation(
            frozen, probe, inside_finder, inside, permutation
        )
        mismatch_baselines[name] = edge_baseline
        mismatch_effects[name] = {}
        inverse_time_effects[name] = {}
    maximum_deleted_packet_error = 0.0
    maximum_deleted_joint_error = 0.0
    maximum_deleted_permutation_error = 0.0
    raw_interactions = {}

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
        packet_error = max(
            _packet_error(outside_deleted.state, outside.state),
            _packet_error(inside_deleted.state, inside.state),
        )
        maximum_deleted_packet_error = max(maximum_deleted_packet_error, packet_error)
        if packet_error > tolerance:
            raise RuntimeError(
                f"Safe-panel packet changed for target {probe.target.event_id}, "
                f"event {event_id}: {packet_error}"
            )

        deleted_factorial = _run_factorial(
            frozen, probe, inside_deleted_finder, inside_deleted, outside_deleted
        )
        outside_effects[event_id] = outside.logit - outside_deleted.logit
        for name in FACTORIAL_COMPONENTS:
            condition_effects[name][event_id] = (
                factorial[name].logit - deleted_factorial[name].logit
            )
        raw_interactions[event_id] = _factorial_interaction(
            condition_effects["recipient_edge_recipient_time"][event_id],
            condition_effects["donor_edge_recipient_time"][event_id],
            condition_effects["recipient_edge_donor_time"][event_id],
            condition_effects["donor_edge_donor_time"][event_id],
        )

        for name, permutation in permutations.items():
            joint_deleted, edge_deleted, inverse_time_deleted = _run_permutation(
                frozen, probe, inside_deleted_finder, inside_deleted, permutation
            )
            joint_error = max(
                abs(joint_deleted.logit - inside_deleted.logit),
                _tensor_error(joint_deleted.state.local, inside_deleted.state.local),
            )
            maximum_deleted_joint_error = max(
                maximum_deleted_joint_error, joint_error
            )
            permutation_error = abs(edge_deleted.logit - inverse_time_deleted.logit)
            maximum_deleted_permutation_error = max(
                maximum_deleted_permutation_error, permutation_error
            )
            mismatch_effects[name][event_id] = (
                mismatch_baselines[name].logit - edge_deleted.logit
            )
            inverse_time_effects[name][event_id] = (
                mismatch_baselines[name].logit - inverse_time_deleted.logit
            )

    named_gate_errors = {
        "trace": trace_error,
        "self_patch": self_patch_error,
        "joint_permutation": maximum_joint_error,
        "inverse_pair": maximum_inverse_pair_error,
        "safe_deletion_packet": maximum_deleted_packet_error,
        "deleted_joint_permutation": maximum_deleted_joint_error,
        "deleted_inverse_pair": maximum_deleted_permutation_error,
    }
    if reconstruction_error is not None:
        named_gate_errors["donor_reconstruction"] = reconstruction_error
    if max(named_gate_errors.values(), default=0.0) > tolerance:
        raise RuntimeError(
            f"Controlled-subtree gate failed for target {probe.target.event_id}: "
            f"errors={named_gate_errors}, tolerance={tolerance}"
        )

    original = compare_profiles(
        outside_effects, condition_effects["recipient_edge_recipient_time"]
    )
    original_distance = original["normalized_l1"]
    conditions = {}
    for name in FACTORIAL_COMPONENTS:
        comparison = compare_profiles(outside_effects, condition_effects[name])
        patched_distance = comparison["normalized_l1"]
        conditions[name] = {
            "logit": factorial[name].logit,
            "dependency_profile": comparison,
            "dependency_distance_absolute_reduction": float(
                original_distance - patched_distance
            ),
            "dependency_distance_recovery": _recovery(
                original_distance, patched_distance
            ),
            "effects": {
                str(key): value for key, value in condition_effects[name].items()
            },
        }

    return {
        "target_event_id": probe.target.event_id,
        "root_side": probe.root_side,
        "eligible": True,
        "valid_count": inside_count,
        "panel_event_ids": panel,
        "excluded_lower_event_ids": sorted(lower_events),
        "outside_effects": {str(key): value for key, value in outside_effects.items()},
        "original_dependency_profile": original,
        "conditions": conditions,
        "factorial_raw_effect_interaction": {
            "by_event": {str(key): value for key, value in raw_interactions.items()},
            "l1_magnitude": float(sum(abs(value) for value in raw_interactions.values())),
        },
        "permutation_gates": permutation_runs,
        "content_lag_mismatch": {
            name: {
                "logit": mismatch_baselines[name].logit,
                "absolute_logit_change_from_original_binding": abs(
                    mismatch_baselines[name].logit - inside.logit
                ),
                "profile_change_from_original_binding": compare_profiles(
                    condition_effects["recipient_edge_recipient_time"],
                    mismatch_effects[name],
                ),
                "profile_distance_from_outside": compare_profiles(
                    outside_effects, mismatch_effects[name]
                ),
                "edge_vs_inverse_time_profile_max_error": max(
                    (
                        abs(
                            mismatch_effects[name][key]
                            - inverse_time_effects[name][key]
                        )
                        for key in panel
                    ),
                    default=0.0,
                ),
                "effects": {
                    str(key): value for key, value in mismatch_effects[name].items()
                },
            }
            for name in permutations
        },
        "identity_gates": {
            "trace_max_absolute_logit_error": trace_error,
            "self_patch_absolute_logit_error": self_patch_error,
            "joint_permutation_max_error": maximum_joint_error,
            "edge_vs_inverse_time_max_error": maximum_inverse_pair_error,
            "safe_deletion_packet_max_error": maximum_deleted_packet_error,
            "deleted_joint_permutation_max_error": maximum_deleted_joint_error,
            "deleted_edge_vs_inverse_time_max_error": maximum_deleted_permutation_error,
            "donor_reconstruction_applicable": reconstruction_applicable,
            "donor_local_reconstruction_error": reconstruction_error,
            "tolerance": tolerance,
            "preregistered_tolerance": preregistered_tolerance,
            "passed_at_preregistered_tolerance": max(
                named_gate_errors.values(), default=0.0
            ) <= preregistered_tolerance,
            "passed": True,
        },
    }


def run(config_path, input_path, count):
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    source = json.loads(Path(input_path).read_text(encoding="utf-8"))
    seed = int(config["seed"])
    cases = [
        run_case(frozen, case, seed)
        for case in source["cases"][:count]
    ]
    eligible = [case for case in cases if case["eligible"]]
    summary = {}
    for name in FACTORIAL_COMPONENTS:
        reductions = [
            case["conditions"][name]["dependency_distance_absolute_reduction"]
            for case in eligible
        ]
        summary[name] = {
            "dependency_distance_absolute_reduction": distribution_record(
                reductions, seed + len(summary)
            ),
            "positive_reduction_count": sum(value > 0 for value in reductions),
            "case_count": len(reductions),
        }
    return {
        "status": "controlled_candidate_subtree_factorial",
        "scope": (
            "equal-count full-K lower-attention Edge x Time intervention; "
            "encoded-time patching, not chronological resampling"
        ),
        "requested_case_count": len(cases),
        "eligible_case_count": len(eligible),
        "all_identity_gates_passed": all(
            case["identity_gates"]["passed"] for case in eligible
        ),
        "identity_gates_passed_at_preregistered_tolerance_count": sum(
            case["identity_gates"]["passed_at_preregistered_tolerance"]
            for case in eligible
        ),
        "summary": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(args.config, args.input, args.count)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"status": result["status"], "output": str(destination.resolve())}))


if __name__ == "__main__":
    main()
