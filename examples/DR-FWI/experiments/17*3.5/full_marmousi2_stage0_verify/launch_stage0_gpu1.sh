#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh

mkdir -p logs results runs
test -s controls.json
test -s configs/s0_ws_v2_strip.yaml
test -s configs/s0_l2_strip.yaml
test ! -e results/run_state.json
test ! -e logs/stage0_verify.log

nohup setsid "$py" -B -u run_stage0_verify.py </dev/null >logs/stage0_verify.log 2>&1 &
pid=$!
echo "$pid" > results/launcher.pid
sleep 1
echo "pid=$pid gpu=$CUDA_VISIBLE_DEVICES state=$PWD/results/run_state.json log=$PWD/logs/stage0_verify.log"
