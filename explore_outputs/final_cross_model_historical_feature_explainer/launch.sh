#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=$1
workers=$2
pids=()
for setup in 'uci TGN 7821' 'uci TGAT 7821' 'wiki TGAT 0' 'reddit TGAT 0' 'reddit TGN 0' 'wiki TGN 11' 'wiki TGN 29' 'wiki TGN 47'; do
    read -r ds arch seed <<< "$setup"
    if [[ $mode == high && $ds == wiki && $arch == TGN && $seed != 11 ]]; then continue; fi
    ( test -f "tables/gate_${ds}_${arch}_${seed}.json"
      ./run.sh source/benchmark.py "$ds" "$arch" "$seed" "$mode" "$workers" ) > "logs/${mode}_${ds}_${arch}_${seed}.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
