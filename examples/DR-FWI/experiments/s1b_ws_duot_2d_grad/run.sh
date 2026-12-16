#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py="$HOME/.conda/envs/deepwave01/bin/python"
mkdir -p logs results
stamp=$(date +%Y%m%d-%H%M%S)
CUDA_VISIBLE_DEVICES=0 "$py" -u run_step.py 0 > "logs/${stamp}_gpu0.log" 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 "$py" -u run_step.py 1 > "logs/${stamp}_gpu1.log" 2>&1 &
b=$!
echo "gpu0=$a gpu1=$b logs=$stamp"
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
