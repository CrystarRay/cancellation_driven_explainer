#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
python_bin="${PYTHON_BIN:-/home/chenruizhang/.conda/envs/TemGX/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_phase() {
    local stage="$1"
    local jobs=()
    for seed in 11 29 47; do
        for shard in 0 1 2; do
            "$python_bin" "$here/source/harness.py" test "$stage" "$seed" --shard "$shard" --nshards 3 > "$here/logs/test-$stage-$seed-$shard.log" 2>&1 &
            jobs+=("$!")
        done
    done
    local failed=0
    for job in "${jobs[@]}"; do wait "$job" || failed=1; done
    return "$failed"
}
run_phase select
run_phase measure
"$python_bin" "$here/source/validate_results.py" test
