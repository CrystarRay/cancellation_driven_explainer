from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .dependency import compare_profiles
from .summarize import distribution_record, proportion_record


def _int_effects(profile, condition):
    return {int(event_id): value for event_id, value in profile["effects"][condition].items()}


def analyze(result_path: str | Path) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    rows = []
    for case in result["cases"]:
        probe = case["probe"]
        profile = case["dependency_profile"]
        boundary = {probe["retimed_event_id"], probe["displaced_event_id"]}
        effects = {
            name: _int_effects(profile, name)
            for name in ("outside_control", "crossing_outside", "crossing_inside", "inside_control")
        }

        def panel(condition, include_boundary):
            return {
                event_id: value
                for event_id, value in effects[condition].items()
                if (event_id in boundary) == include_boundary
            }

        def excess(include_boundary):
            outside = compare_profiles(
                panel("outside_control", include_boundary),
                panel("crossing_outside", include_boundary),
            )["normalized_l1"]
            crossing = compare_profiles(
                panel("crossing_outside", include_boundary),
                panel("crossing_inside", include_boundary),
            )["normalized_l1"]
            inside = compare_profiles(
                panel("crossing_inside", include_boundary),
                panel("inside_control", include_boundary),
            )["normalized_l1"]
            return crossing - max(outside, inside)

        full = profile["comparisons"]["crossing"]["normalized_l1"] - max(
            profile["comparisons"]["outside_control"]["normalized_l1"],
            profile["comparisons"]["inside_control"]["normalized_l1"],
        )
        rows.append(
            {
                "target_event_id": probe["target"]["event_id"],
                "root_side": probe["root_side"],
                "full_dependency_excess": full,
                "nonboundary_dependency_excess": excess(False),
                "boundary_only_dependency_excess": excess(True),
                "occurrence_symmetric_difference": case["comparisons"]["crossing"][
                    "occurrence_symmetric_difference"
                ],
                "absolute_logit_change": case["comparisons"]["crossing"][
                    "absolute_logit_change"
                ],
            }
        )
    frame = pd.DataFrame(rows)

    def describe(column):
        values = frame[column].tolist()
        return {
            "distribution": distribution_record(values, result["seed"]),
            "positive": proportion_record(int((frame[column] > 0).sum()), len(frame)),
            "at_least_0_1": proportion_record(
                int((frame[column] >= 0.1).sum()), len(frame)
            ),
        }

    return {
        "status": "posthoc_mechanism_decomposition",
        "source_result": str(Path(result_path).resolve()),
        "boundary_definition": "retimed_and_displaced_event_ids",
        "full_dependency_excess": describe("full_dependency_excess"),
        "nonboundary_dependency_excess": describe("nonboundary_dependency_excess"),
        "boundary_only_dependency_excess": describe("boundary_only_dependency_excess"),
        "spearman": {
            "occurrence_diff_vs_full_dependency_excess": float(
                frame["occurrence_symmetric_difference"].corr(
                    frame["full_dependency_excess"], method="spearman"
                )
            ),
            "occurrence_diff_vs_nonboundary_dependency_excess": float(
                frame["occurrence_symmetric_difference"].corr(
                    frame["nonboundary_dependency_excess"], method="spearman"
                )
            ),
            "nonboundary_dependency_excess_vs_absolute_logit_change": float(
                frame["nonboundary_dependency_excess"].corr(
                    frame["absolute_logit_change"], method="spearman"
                )
            ),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    analysis = analyze(args.input)
    destination = Path(args.output)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(analysis, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"output": str(destination.resolve()), "status": analysis["status"]}))


if __name__ == "__main__":
    main()

