#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-}"
if [[ "$mode" == adaptive ]]; then
    printf 'V3-B (adaptive) is disabled.\n' >&2
    exit 2
fi
case "$mode" in
    diagnose) script=diagnose_v3.py ;;
    fixed) script=run_v3.py ;;
    compare) script=compare_v3.py ;;
    *) printf 'Usage: bash launch.sh {diagnose|fixed|compare} [options]\n' >&2; exit 2 ;;
esac
shift
mkdir -p logs
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/logs/matplotlib" TZ=Asia/Shanghai
bootstrap=/home1/jiangdx/.conda/envs/adfwi/bin/python
mapfile -t defaults < <("$bootstrap" -c '
import json
from pathlib import Path
source = Path(json.loads(Path("config.json").read_text())["source_v2"]["directory"])
gpu = json.loads((source / "config.json").read_text())["gpu"]
print(gpu["physical_index"], gpu["uuid"], gpu["python"], sep="\n")
')
gpu_uuid="${V3_GPU_UUID:-${defaults[1]}}"
python="${V3_PYTHON:-${defaults[2]}}"
if [[ "$mode" != compare ]]; then
    gpu_selector="${V3_GPU_UUID:-${defaults[0]}}"
    binding="$(nvidia-smi -i "$gpu_selector" --query-gpu=uuid,name --format=csv,noheader)"
    if [[ "$gpu_uuid" != GPU-* || "$binding" != "$gpu_uuid, NVIDIA "* ]]; then
        printf 'GPU binding differs from the selected UUID %s (%s).\n' "$gpu_uuid" "$binding" >&2
        exit 1
    fi
    if [[ -z "${V3_GPU_UUID:-}" && "$binding" != "$gpu_uuid, NVIDIA A100"* ]]; then
        printf 'The frozen V2 default expects an NVIDIA A100.\n' >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$gpu_uuid"
    exec 9>"logs/$gpu_uuid.lock"
    if ! flock -n 9; then
        printf 'A V3 command already holds the GPU lock for %s.\n' "$gpu_uuid" >&2
        exit 1
    fi
    busy="$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader,nounits)"
    if [[ -n "$busy" ]]; then
        printf 'GPU %s already has compute PIDs %s.\n' "$gpu_uuid" "$busy" >&2
        exit 1
    fi
fi
log="$(mktemp "$PWD/logs/$mode.$(date +%Y%m%d-%H%M%S).XXXXXXXX.log")"
printf 'PID %s  %s\n' "$$" "$log"
exec >"$log" 2>&1
printf 'Started %s on %s, PID %s, mode %s, GPU %s\n' "$(date -Iseconds)" "$(hostname)" "$$" "$mode" "$gpu_uuid"
exec "$python" -u "$PWD/$script" "$@"
