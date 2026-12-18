#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -s controls.json
test ! -e results/run_state.json
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mpl" NVIDIA_TF32_OVERRIDE=0
py="$HOME/.conda/envs/deepwave01/bin/python"
nohup setsid "$py" -B -u dispatch_s3a.py </dev/null >>logs/dispatch.log 2>&1 &
pid=$!
sleep 2
kill -0 "$pid"
echo "pid=$pid state=$PWD/results/run_state.json"
