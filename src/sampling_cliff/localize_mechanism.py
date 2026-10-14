from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import load_config, load_dataset, resolve_path
from .model import _load_qiea_classes, build_neighbor_finder
from .overlay import RetimedNeighborFinder
from .schemas import BoundaryProbe, TargetEvent
from .summarize import distribution_record, proportion_record
from .trace import trace_receptive_field


def event_structural_signatures(trace, event_id: int) -> Counter:
    """Occurrence multiset without time values, for structural-path comparison."""
    return Counter(
        (
            row.root_side,
            row.depth,
            row.path,
            row.query_node,
            row.slot,
            row.neighbor_node,
            row.event_id,
        )
        for row in trace
        if row.event_id == event_id
    )


def _describe_target_values(values, seed):
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {
        "distribution": distribution_record(finite, seed),
        "positive": proportion_record(sum(value > 0.0 for value in finite), len(finite)),
    }


def localize(config_path: str | Path, result_path: str | Path) -> dict:
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, root)
    finder_class, _ = _load_qiea_classes(
        resolve_path(config["paths"]["qiea_root"], root)
    )
    base_finder = build_neighbor_finder(data.events, finder_class)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    num_layers = int(config["model"]["num_layers"])
    num_neighbors = int(config["model"]["num_neighbors"])
    seed = int(config["seed"])
    target_rows = []
    event_rows = []

    for case in result["cases"]:
        stored_probe = case["probe"]
        target = TargetEvent(**stored_probe["target"])
        probe = BoundaryProbe(
            target=target,
            **{key: value for key, value in stored_probe.items() if key != "target"},
        )
        times = {
            "outside_control": probe.outside_control_time,
            "crossing_outside": probe.crossing_outside_time,
            "crossing_inside": probe.crossing_inside_time,
            "inside_control": probe.inside_control_time,
        }
        traces = {}
        for name, timestamp in times.items():
            traces[name] = trace_receptive_field(
                RetimedNeighborFinder(base_finder, {probe.retimed_event_id: timestamp}),
                target,
                num_layers=num_layers,
                num_neighbors=num_neighbors,
            )
        effects = {
            name: {int(event_id): value for event_id, value in values.items()}
            for name, values in case["dependency_profile"]["effects"].items()
        }
        boundary = {probe.retimed_event_id, probe.displaced_event_id}
        group_excesses = {"unchanged": [], "changed": [], "absent_both": []}
        for event_id in case["dependency_profile"]["event_ids"]:
            if event_id in boundary:
                continue
            outside_signature = event_structural_signatures(
                traces["crossing_outside"], event_id
            )
            inside_signature = event_structural_signatures(
                traces["crossing_inside"], event_id
            )
            if not outside_signature and not inside_signature:
                group = "absent_both"
            elif outside_signature == inside_signature:
                group = "unchanged"
            else:
                group = "changed"
            crossing_change = abs(
                effects["crossing_inside"][event_id]
                - effects["crossing_outside"][event_id]
            )
            control_change = max(
                abs(
                    effects["crossing_outside"][event_id]
                    - effects["outside_control"][event_id]
                ),
                abs(
                    effects["inside_control"][event_id]
                    - effects["crossing_inside"][event_id]
                ),
            )
            excess = crossing_change - control_change
            group_excesses[group].append(excess)
            event_rows.append(
                {
                    "target_event_id": target.event_id,
                    "event_id": event_id,
                    "structural_group": group,
                    "crossing_absolute_effect_change": crossing_change,
                    "max_control_absolute_effect_change": control_change,
                    "effect_change_excess": excess,
                }
            )
        target_row = {"target_event_id": target.event_id}
        for group, values in group_excesses.items():
            target_row[f"{group}_event_count"] = len(values)
            target_row[f"{group}_mean_excess"] = (
                None if not values else float(np.mean(values))
            )
        if group_excesses["unchanged"] and group_excesses["changed"]:
            target_row["changed_minus_unchanged_mean_excess"] = float(
                np.mean(group_excesses["changed"])
                - np.mean(group_excesses["unchanged"])
            )
        else:
            target_row["changed_minus_unchanged_mean_excess"] = None
        target_rows.append(target_row)

    return {
        "status": "posthoc_mechanism_localization",
        "source_result": str(Path(result_path).resolve()),
        "unit_of_summary": "target",
        "structural_signature_excludes_time_values": True,
        "interpretation_boundary": (
            "unchanged structural signatures cannot distinguish attention redistribution "
            "from discontinuous time-encoding interactions"
        ),
        "target_level_summary": {
            "unchanged_structural_events_mean_excess": _describe_target_values(
                [row["unchanged_mean_excess"] for row in target_rows], seed
            ),
            "changed_structural_events_mean_excess": _describe_target_values(
                [row["changed_mean_excess"] for row in target_rows], seed + 1
            ),
            "changed_minus_unchanged_mean_excess": _describe_target_values(
                [row["changed_minus_unchanged_mean_excess"] for row in target_rows],
                seed + 2,
            ),
            "targets_with_unchanged_events": sum(
                row["unchanged_event_count"] > 0 for row in target_rows
            ),
            "targets_with_changed_events": sum(
                row["changed_event_count"] > 0 for row in target_rows
            ),
            "targets_with_both_groups": sum(
                row["changed_minus_unchanged_mean_excess"] is not None
                for row in target_rows
            ),
        },
        "target_rows": target_rows,
        "event_rows": event_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    analysis = localize(args.config, args.input)
    destination = Path(args.output)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(analysis, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"status": analysis["status"], "output": str(destination.resolve())}))


if __name__ == "__main__":
    main()

