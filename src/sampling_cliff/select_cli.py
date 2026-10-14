from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_config, load_dataset, resolve_path
from .model import _load_qiea_classes, build_neighbor_finder
from .selection import select_boundary_probes


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze Sampling Cliff structural selection")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = load_config(args.config)
    data = load_dataset(config, root)
    finder_class, _ = _load_qiea_classes(
        resolve_path(config["paths"]["qiea_root"], root)
    )
    finder = build_neighbor_finder(data.events, finder_class)
    pilot = config["pilot"]
    _, manifest = select_boundary_probes(
        data.events,
        finder,
        dataset=data.name,
        seed=int(config["seed"]),
        test_start_ratio=float(pilot["test_start_ratio"]),
        target_count=int(pilot["target_count"]),
        k=int(config["model"]["num_neighbors"]),
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"output": str(destination.resolve()), "selected_count": manifest["selected_count"]}))


if __name__ == "__main__":
    main()

