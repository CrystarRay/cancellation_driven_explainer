#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
target=$(realpath -m "${1:?Provide a fresh sibling directory}")
[[ ! -e "$target" && "$(dirname "$root")" == "$(dirname "$target")" ]] || { echo 'Use a new sibling directory' >&2; exit 2; }
mkdir -p "$target"/{tables,figures,examples,locks,runs}
cp -R "$root/source" "$root/run.sh" "$root/PROTOCOL.md" "$root/reproduce.sh" "$target/"
cd "$target"
./run.sh source/common3.py
for phase in dev tournament combine refine; do
    ./run.sh source/run3.py "$phase"
    ./run.sh source/control3.py "$phase"
done
./run.sh source/diagnose3.py
./run.sh source/revisit3.py
./run.sh source/run3.py prune
./run.sh source/control3.py prune
./run.sh source/seal3.py
for phase in test wide; do ./run.sh source/run3.py "$phase"; done
for dataset in wiki reddit; do ./run.sh source/serve_test3.py "$dataset"; done
./run.sh source/analyze3.py
./run.sh source/conflict3.py
./run.sh source/supplement3.py
./run.sh source/release_checks3.py
./run.sh source/figures3.py
./run.sh source/report3.py
./run.sh source/final_audit3.py
