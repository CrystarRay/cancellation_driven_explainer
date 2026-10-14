from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_config, load_dataset
from .metrics import compare_traces
from .model import FrozenTGAT
from .overlay import RetimedNeighborFinder
from .schemas import BoundaryProbe, TargetEvent
from .trace import trace_receptive_field


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = load_config(args.config)
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    verified = []
    names = ("outside_control", "crossing_outside", "crossing_inside", "inside_control")
    for case in result["cases"][: args.count]:
        stored = case["probe"]
        target = TargetEvent(**stored["target"])
        probe = BoundaryProbe(
            target=target, **{key: value for key, value in stored.items() if key != "target"}
        )
        timestamps = {
            "outside_control": probe.outside_control_time,
            "crossing_outside": probe.crossing_outside_time,
            "crossing_inside": probe.crossing_inside_time,
            "inside_control": probe.inside_control_time,
        }
        traces = {}
        for name in names:
            finder = RetimedNeighborFinder(
                frozen.neighbor_finder, {probe.retimed_event_id: timestamps[name]}
            )
            logit = frozen.logit(target, neighbor_finder=finder)
            if logit != case["conditions"][name]["logit"]:
                raise RuntimeError(f"Logit repeat mismatch for target {target.event_id}: {name}")
            traces[name] = trace_receptive_field(
                finder,
                target,
                num_layers=frozen.num_layers,
                num_neighbors=frozen.num_neighbors,
            )
        pairs = {
            "outside_control": ("outside_control", "crossing_outside"),
            "crossing": ("crossing_outside", "crossing_inside"),
            "inside_control": ("crossing_inside", "inside_control"),
        }
        for pair_name, (left, right) in pairs.items():
            repeated = compare_traces(traces[left], traces[right])
            for key, value in repeated.items():
                if value != case["comparisons"][pair_name][key]:
                    raise RuntimeError(
                        f"Trace repeat mismatch for target {target.event_id}: {pair_name}.{key}"
                    )
        verified.append(target.event_id)
    print(json.dumps({"status": "pass", "verified_target_event_ids": verified}, indent=2))


if __name__ == "__main__":
    main()

