from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_config, load_dataset
from .dependency import compare_profiles, deletion_profile
from .model import FrozenTGAT
from .schemas import BoundaryProbe, TargetEvent
from .summarize import distribution_record, proportion_record


def _comparison(effects, left, right):
    return compare_profiles(effects[left], effects[right])


def _excess(comparisons):
    return comparisons["crossing"]["normalized_l1"] - max(
        comparisons["outside_control"]["normalized_l1"],
        comparisons["inside_control"]["normalized_l1"],
    )


def _describe(values, seed):
    return {
        "distribution": distribution_record(values, seed),
        "positive": proportion_record(sum(value > 0.0 for value in values), len(values)),
    }


def run(config_path, result_path, localization_path, count):
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    localization = json.loads(Path(localization_path).read_text(encoding="utf-8"))
    groups = {
        (row["target_event_id"], row["event_id"]): row["structural_group"]
        for row in localization["event_rows"]
    }
    seed = int(config["seed"])
    case_rows = []
    effect_rows = []
    for case in result["cases"][:count]:
        stored = case["probe"]
        target = TargetEvent(**stored["target"])
        probe = BoundaryProbe(
            target=target, **{key: value for key, value in stored.items() if key != "target"}
        )
        times = {
            "outside_control": probe.outside_control_time,
            "crossing_outside": probe.crossing_outside_time,
            "crossing_inside": probe.crossing_inside_time,
            "inside_control": probe.inside_control_time,
        }
        event_ids = case["dependency_profile"]["event_ids"]
        effects = {}
        for name, timestamp in times.items():
            baseline, condition_effects = deletion_profile(
                frozen,
                target,
                frozen.neighbor_finder,
                {probe.retimed_event_id: timestamp},
                event_ids,
                backfill=False,
            )
            if baseline != case["conditions"][name]["logit"]:
                raise RuntimeError(
                    f"Fixed-window baseline mismatch: target={target.event_id}, condition={name}"
                )
            effects[name] = condition_effects
        comparisons = {
            "outside_control": _comparison(
                effects, "outside_control", "crossing_outside"
            ),
            "crossing": _comparison(effects, "crossing_outside", "crossing_inside"),
            "inside_control": _comparison(
                effects, "crossing_inside", "inside_control"
            ),
        }
        boundary = {probe.retimed_event_id, probe.displaced_event_id}
        nonboundary_effects = {
            name: {event_id: value for event_id, value in values.items() if event_id not in boundary}
            for name, values in effects.items()
        }
        nonboundary_comparisons = {
            "outside_control": _comparison(
                nonboundary_effects, "outside_control", "crossing_outside"
            ),
            "crossing": _comparison(
                nonboundary_effects, "crossing_outside", "crossing_inside"
            ),
            "inside_control": _comparison(
                nonboundary_effects, "crossing_inside", "inside_control"
            ),
        }
        group_values = {"unchanged": [], "changed": []}
        for event_id in event_ids:
            if event_id in boundary:
                continue
            group = groups[(target.event_id, event_id)]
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
            if group in group_values:
                group_values[group].append(excess)
            effect_rows.append(
                {
                    "target_event_id": target.event_id,
                    "event_id": event_id,
                    "structural_group": group,
                    "fixed_window_effect_change_excess": excess,
                }
            )
        backfill_comparisons = case["dependency_profile"]["comparisons"]
        backfill_excess = backfill_comparisons["crossing"]["normalized_l1"] - max(
            backfill_comparisons["outside_control"]["normalized_l1"],
            backfill_comparisons["inside_control"]["normalized_l1"],
        )
        case_rows.append(
            {
                "target_event_id": target.event_id,
                "fixed_window_full_excess": _excess(comparisons),
                "fixed_window_nonboundary_excess": _excess(nonboundary_comparisons),
                "backfill_full_excess": backfill_excess,
                "unchanged_mean_excess": None
                if not group_values["unchanged"]
                else float(np.mean(group_values["unchanged"])),
                "changed_mean_excess": None
                if not group_values["changed"]
                else float(np.mean(group_values["changed"])),
            }
        )
    frame = pd.DataFrame(case_rows)
    unchanged = frame["unchanged_mean_excess"].dropna().tolist()
    changed = frame["changed_mean_excess"].dropna().tolist()
    both = frame.dropna(subset=["unchanged_mean_excess", "changed_mean_excess"])
    differences = (
        both["changed_mean_excess"] - both["unchanged_mean_excess"]
    ).tolist()
    return {
        "status": "posthoc_fixed_window_diagnostic",
        "selection": "first-20-frozen-sha256-manifest-cases",
        "case_count": len(case_rows),
        "deletion_semantics": "mask-after-recent-k-without-backfill",
        "interpretation": (
            "conditional deletion interaction without deletion-induced backfill; "
            "not a chronological history-removal counterfactual"
        ),
        "summary": {
            "fixed_window_full_excess": _describe(
                frame["fixed_window_full_excess"].tolist(), seed
            ),
            "fixed_window_nonboundary_excess": _describe(
                frame["fixed_window_nonboundary_excess"].tolist(), seed + 1
            ),
            "unchanged_structural_events_mean_excess": _describe(unchanged, seed + 2),
            "changed_structural_events_mean_excess": _describe(changed, seed + 3),
            "changed_minus_unchanged_mean_excess": _describe(differences, seed + 4),
            "spearman_backfill_vs_fixed_full_excess": float(
                frame["backfill_full_excess"].corr(
                    frame["fixed_window_full_excess"], method="spearman"
                )
            ),
        },
        "case_rows": case_rows,
        "effect_rows": effect_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--localization", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    diagnostic = run(args.config, args.input, args.localization, args.count)
    destination = Path(args.output)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(diagnostic, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"status": diagnostic["status"], "output": str(destination.resolve())}))


if __name__ == "__main__":
    main()

