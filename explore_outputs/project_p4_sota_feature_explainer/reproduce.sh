#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
target=$(realpath -m "${1:?Provide a new sibling directory for this run}")
[[ "$(dirname "$target")" == "$(dirname "$root")" && ! -e "$target" ]] || { echo 'Use a fresh sibling directory for the replica' >&2; exit 2; }
mkdir "$target"
mkdir -p "$target"/{tables,figures,examples,locks,runs}
cp -R "$root/source" "$root/run.sh" "$root/PROTOCOL.md" "$root/REPRODUCE.md" "$root/reproduce.sh" "$target/"
cd "$target"
./run.sh source/core4.py
./run.sh source/bench4.py
for phase in dev select combine refine prune; do
    ./run.sh source/runner4.py "$phase"
    ./run.sh source/control4.py "$phase"
done
for phase in test wide; do ./run.sh source/runner4.py "$phase"; done
./run.sh source/supp4.py
./run.sh source/interactions4.py
./run.sh source/prunecheck4.py
for ds in wiki reddit; do ./run.sh source/serve4.py "$ds"; done
./run.sh source/analysis4.py
./run.sh source/reference_audit4.py
./run.sh source/strict4.py
./run.sh source/coverage4.py
./run.sh source/figures4.py
./run.sh source/reports4.py
./run.sh source/release4.py
