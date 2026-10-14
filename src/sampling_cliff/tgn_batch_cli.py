from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tgn_batch_replay import build_selection_manifest, run_tgn_batch_replay


def main() -> None:
    parser = argparse.ArgumentParser(description="Select or run the TGN replay batch")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    if args.select_only:
        result = build_selection_manifest(args.config)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    else:
        result = run_tgn_batch_replay(args.config, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
