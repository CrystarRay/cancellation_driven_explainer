#!/bin/bash
set -eu
cd "$(dirname "$0")"
pids=()
for z in 'wiki TGN 11' 'wiki TGAT 0' 'reddit TGN 0' 'reddit TGAT 0' 'uci TGN 7821' 'uci TGAT 7821'; do
 read -r ds a s <<< "$z"
 ( ./run.sh source/small.py "$ds" "$a" "$s" && ./run.sh source/benchmark.py "$ds" "$a" "$s" pilot 4 ) > "logs/cost_${ds}_${a}_${s}.log" 2>&1 &
 pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
