from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_config, load_dataset, resolve_path
from .matched_k import run_matched_k, select_matched_probes
from .model import _load_qiea_classes, build_neighbor_finder


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-target K=5/10/20 TGAT robustness")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--freeze-selection", action="store_true")
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.freeze_selection:
        config = load_config(args.config)
        data = load_dataset(config, root)
        finder_class, _ = _load_qiea_classes(resolve_path(config["paths"]["qiea_root"], root))
        finder = build_neighbor_finder(data.events, finder_class)
        settings = config["matched_k"]
        _, manifest = select_matched_probes(
            data.events,
            finder,
            dataset=data.name,
            seed=int(config["seed"]),
            test_start_ratio=float(settings["test_start_ratio"]),
            target_count=int(settings["target_count"]),
            k_values=tuple(int(k) for k in settings["k_values"]),
        )
        manifest["dataset"] = data.name
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(destination)
        print(json.dumps({"output": str(destination.resolve()), "selected_count": manifest["selected_count"]}, indent=2))
        return
    if not args.manifest:
        parser.error("--manifest is required unless --freeze-selection is used")
    result = run_matched_k(
        args.config, args.manifest, args.output, case_limit=args.case_limit
    )
    print(
        json.dumps(
            {
                "output": result["output_path"],
                "executed_case_count": result["executed_case_count"],
                "identity_gates_by_k": result["identity_gates_by_k"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
