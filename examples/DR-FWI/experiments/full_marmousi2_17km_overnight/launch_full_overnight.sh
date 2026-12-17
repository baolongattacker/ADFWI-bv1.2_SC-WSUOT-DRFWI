#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
test -s controls.json
test ! -e results/run_state.json
test ! -e logs/dispatch.log
nohup setsid "$py" -B -u dispatch_full.py </dev/null >logs/dispatch.log 2>&1 &
p=$!
sleep 1
echo "launcher=$p state=$PWD/results/run_state.json"
