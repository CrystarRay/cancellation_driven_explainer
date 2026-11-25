#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?provide a new empty workspace path}"
mkdir "$dest"
dest="$(cd "$dest" && pwd)"
mkdir "$dest/explore_outputs"
for exp in "$here"/../*; do
    if [ "$(basename "$exp")" != project_p2_multibranch ]; then ln -s "$(realpath "$exp")" "$dest/explore_outputs/$(basename "$exp")"; fi
done
out="$dest/explore_outputs/project_p2_multibranch"
mkdir -p "$out"/{tables,locks,runs,figures,examples}
cp -r "$here/source" "$here/run.sh" "$here/PROTOCOL.md" "$here/PRUNING_PLAN.md" "$out/"
cd "$out"
./run.sh source/base.py
./run.sh source/foundation.py
for graph in wiki reddit; do
    seed=11; if [ "$graph" = reddit ];then seed=0;fi
    ./run.sh source/runner_p2.py dev "$graph" "$seed"
    ./run.sh source/diagnostics.py "$graph"
    ./run.sh source/allocation.py "$graph"
    ./run.sh source/runner_p2.py refine "$graph" "$seed"
done
./run.sh source/controller.py tournament
for phase in combine prune; do
    ./run.sh source/runner_p2.py "$phase" wiki 11
    ./run.sh source/runner_p2.py "$phase" reddit 0
    if [ "$phase" = combine ];then ./run.sh source/controller.py combination;fi
done
./run.sh source/prune_freeze.py
for seed in 11 29 47; do
    ./run.sh source/runner_p2.py test wiki "$seed"
    ./run.sh source/matched.py wiki "$seed"
done
./run.sh source/runner_p2.py test reddit 0
./run.sh source/matched.py reddit 0
for graph in wiki reddit; do
    ./run.sh source/extra.py "$graph"
    ./run.sh source/throughput.py "$graph"
done
./run.sh source/analyze.py
./run.sh source/report.py
./run.sh source/figures.py
./run.sh source/check.py
./run.sh source/release.py
