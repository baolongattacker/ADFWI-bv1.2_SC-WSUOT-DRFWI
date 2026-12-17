#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
if [[ -n "${1:-}" && -e "/proc/$1" ]]; then
    pidwait -s "$1" -x python || test ! -e "/proc/$1"
fi
test -s frozen_full_25m/qc_report.json
test -s frozen_full_12p5m/qc_report.json
exec "$py" -B -u probe_full_marmousi.py
