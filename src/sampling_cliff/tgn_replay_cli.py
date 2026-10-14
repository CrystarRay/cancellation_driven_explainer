from __future__ import annotations

import argparse
import json

from .tgn_replay import run_tgn_replay_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen TGN replay smoke")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_tgn_replay_smoke(args.config, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
