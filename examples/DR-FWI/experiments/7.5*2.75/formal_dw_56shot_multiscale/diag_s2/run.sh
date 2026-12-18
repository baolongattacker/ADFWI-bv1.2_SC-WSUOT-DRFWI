#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 MPLBACKEND=Agg
py="$HOME/.conda/envs/deepwave01/bin/python"
MPLCONFIGDIR="$PWD/.mpl0" "$py" -B -u gradients.py 0 >>gpu0.log 2>&1 &
a=$!
MPLCONFIGDIR="$PWD/.mpl1" "$py" -B -u gradients.py 1 >>gpu1.log 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
