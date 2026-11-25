#!/usr/bin/env bash
set -euo pipefail
original=$(cd -- "$(dirname -- "$0")" && pwd -P)
parent=$(dirname -- "$original")
name=${1:-project_p6_replica}
[[ $# -le 1 && "$name" =~ ^[[:alnum:]_-]+$ ]] || exit 2
destination="$parent/$name"
mkdir -- "$destination"
cp -r -- "$original/source" "$original/run.sh" "$original/stages.sh" "$original/reproduce.sh" "$original/PROTOCOL.md" "$original/REPRODUCE.md" "$destination/"
cd -- "$destination"
mkdir -- locks runs logs tables figures census examples
stage() {
    local script=$1
    shift
    ./run.sh "source/$script.py" "$@" > "logs/$script${1:+_$1}.log" 2>&1
}
stage common6
stage diagnose6
stage bench6 dev
stage diagnostics6
stage supp6 budget
stage decide6 dev
stage bench6 select
stage decide6 select
stage bench6 combine
./stages.sh
stage systems6 setup
stage systems6
stage analysis6
stage figures6
stage report6
stage check6
./run.sh source/check6.py --check
