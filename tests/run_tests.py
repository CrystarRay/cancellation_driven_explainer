from __future__ import annotations

import importlib.util
from pathlib import Path


def main() -> None:
    count = 0
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in sorted(dir(module)):
            function = getattr(module, name)
            if name.startswith("test_") and callable(function):
                function()
                print(f"PASS {path.name}::{name}")
                count += 1
    print(f"{count} tests passed")


if __name__ == "__main__":
    main()

