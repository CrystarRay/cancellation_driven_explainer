"""Run official entrypoints in isolation. Outputs are NOT cross-host table cells."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

EXTERNAL = Path("/home/chenruizhang/projects/LLM_Counterfactual_for_gnn")
LOCAL = Path(__file__).resolve().parents[1] / "sources"
SOURCES = {
    "temgx": (EXTERNAL / "TemGX", "3d2f2450889ab4e1a5564f709fd3553e0facd854", "link/scripts/temgx.py"),
    "cody": (LOCAL / "CoDy", "0a004c2ad171b7ded59751c2179b64bf7738693a", "scripts/evaluate_cf_explainer.py"),
    "tempme": (LOCAL / "TempME", "d241a24b859196e9768bc8f8b1490e82da33c477", "temp_exp_main.py"),
}


def command(method, python, arguments):
    source, commit, entry = SOURCES[method]
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "*.py"], text=True)
    if actual != commit or dirty:
        raise RuntimeError("Official Python source changed; audit and repin before running")
    libraries = [source, source / "scripts", source / "link", source / "link/scripts",
                 source / "submodules/tgn", source / "submodules/ttgn",
                 source / "link/submodules/tgn", source / "link/submodules/ttgn"]
    if method == "cody":
        for name, revision in [("tgn", "0f0469cd50a6149c4f9fde3e5ab1db5ada973582"),
                               ("ttgn", "2cf9ca971bfd7f7f33ac9fb557a4dd4a5275bb00")]:
            dependency = source / "submodules" / name
            actual = subprocess.check_output(["git", "-C", str(dependency), "rev-parse", "HEAD"], text=True).strip()
            if actual != revision:
                raise RuntimeError(f"Wrong official CoDy submodule revision: {name}")
            libraries.append(dependency)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, libraries)),
                       PYTHONDONTWRITEBYTECODE="1")
    return [str(python), str(source / entry), *arguments], environment, commit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=SOURCES)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    arguments = argv[split + 1:]
    # Do not resolve the venv's executable symlink: that escapes the venv.
    cmd, env, commit = command(args.method, args.python.absolute(), arguments)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"method": args.method, "commit": commit, "command": cmd,
                "track": "official native, separate from TGNNSHAP-host table"}
    (output / "invocation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "stdout.log").open("w") as log:
        result = subprocess.run(cmd, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
    metadata["returncode"] = result.returncode
    (output / "invocation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    sys.exit(result.returncode)
