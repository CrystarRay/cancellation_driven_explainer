from __future__ import annotations

import argparse
import json

from .experiment import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TGAT Sampling Cliff diagnostic pilot")
    parser.add_argument("--config", default="configs/wikipedia.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(args.config, args.output)
    summary = {
        "status": result["status"],
        "valid_case_count": result["valid_case_count"],
        "identity_gate": result["identity_gate"],
        "output_path": result["output_path"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

