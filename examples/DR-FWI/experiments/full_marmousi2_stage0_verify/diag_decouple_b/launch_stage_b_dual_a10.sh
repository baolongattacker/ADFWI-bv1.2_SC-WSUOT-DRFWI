#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=''
test ! -e results/run_state.json
set -o noclobber
nohup setsid -f bash -c 'echo $$ > logs/controller.pid; exec "$1" -B controller.py' _ "$py" </dev/null >logs/controller.log 2>&1
