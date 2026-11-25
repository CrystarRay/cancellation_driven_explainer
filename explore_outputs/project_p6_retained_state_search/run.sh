#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
cd "$(dirname "$0")"
exec "${S4_PYTHON:-/home/chenruizhang/.conda/envs/TemGX/bin/python}" "$@"
