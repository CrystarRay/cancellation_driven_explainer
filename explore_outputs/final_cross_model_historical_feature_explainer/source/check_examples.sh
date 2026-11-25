#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
for task in 'wiki TGN 11' 'wiki TGN 29' 'wiki TGN 47' 'wiki TGAT 0' 'reddit TGN 0' 'reddit TGAT 0' 'uci TGN 7821' 'uci TGAT 7821'; do
    read -r dataset model seed <<< "$task"
    ./run.sh source/validate_examples.py "$dataset" "$model" "$seed"
done
