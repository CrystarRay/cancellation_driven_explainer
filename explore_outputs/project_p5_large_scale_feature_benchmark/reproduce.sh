#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
parent=$(dirname -- "$src")
name=${1:-project_p5_replica}
if [[ $# -gt 1 || ! $name =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Expected a new sibling directory name." >&2
    exit 2
fi
dst=$parent/$name
mkdir -- "$dst"
cp -r -- "$src/source" "$src/run.sh" "$src/reproduce.sh" "$src/PROTOCOL.md" "$src/REPRODUCE.md" "$dst/"
cd -- "$dst"
mkdir -- locks census examples figures logs runs tables
cp -- "$src/locks/diagnostic_policy.md" locks/
run_stage() {
    local script=$1
    shift
    ./run.sh "source/$script.py" "$@" > "logs/$script${1:+_$1}.log" 2>&1
}
run_stage base5
run_stage census5
run_stage enroll5
run_stage run5 dev
run_stage run5 test
for stage in competitors5 diag5 ig5 system5 workload5 analyze5 detail5 audit5 fig5 report5 release5; do
    run_stage "$stage"
done
./run.sh source/release5.py --check
