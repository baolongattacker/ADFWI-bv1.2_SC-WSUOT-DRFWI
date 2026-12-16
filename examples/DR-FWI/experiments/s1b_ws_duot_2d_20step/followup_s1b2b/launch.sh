#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mpl" NVIDIA_TF32_OVERRIDE=0
py="$HOME/.conda/envs/deepwave01/bin/python"
mkdir -p logs configs runs results/figures
test ! -e results/run_state.json
test ! -e controls.json
"$py" -Bu prepare_configs.py prepare | tee logs/precheck.log
nohup setsid "$py" -Bu prepare_configs.py dispatch </dev/null >>logs/dispatch.log 2>&1 &
echo "launcher=$! state=$PWD/results/run_state.json"
