#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
stage() { ./run.sh "source/$1.py" "$2" > "logs/${1}_${2}.log" 2>&1; }
stage decide6 combine
stage bench6 refine
stage decide6 refine
ph=prune
i=0
while [[ ! -f locks/final.json ]]; do
    stage bench6 "$ph"
    stage decide6 "$ph"
    i=$((i+1))
    ph=prune$i
done
stage final6 freeze
stage final6 cost &
cost_worker=$!
stage supp6 signal &
signal_worker=$!
stage bench6 test
wait "$cost_worker"
wait "$signal_worker"
