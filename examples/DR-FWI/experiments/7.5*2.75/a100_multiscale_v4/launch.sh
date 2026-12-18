#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode="${1:-formal}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    formal|preflight|smoke) [[ $# -eq 0 ]] ;;
    arm)
        [[ $# -eq 1 ]] || exit 2
        case "$1" in
            l2_to_multiscale_l2|ws_to_multiscale_l2|hybrid_to_multiscale_l2) arm="$1" ;;
            *) printf 'Unknown V4 arm: %s\n' "$1" >&2; exit 2 ;;
        esac
        ;;
    *) printf 'Usage: V4_GPU_UUID=GPU-… bash launch.sh {preflight|smoke|formal|arm ARM}\n' >&2; exit 2 ;;
esac

mkdir -p logs
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/logs/matplotlib" TZ=Asia/Shanghai
py="${V4_PYTHON:-/home1/jiangdx/.conda/envs/adfwi/bin/python}"
gpu="${V4_GPU_UUID:-}"
if [[ "$mode" != preflight && -z "$gpu" && -f frozen/benchmark_probe.json ]]; then
    gpu="$("$py" -B -c 'import json; print(json.load(open("frozen/benchmark_probe.json"))["runtime"]["gpu_uuid"])')"
fi
if [[ "$gpu" != GPU-* ]]; then
    printf 'Set V4_GPU_UUID to a free physical GPU UUID.\n' >&2
    exit 2
fi
gpu_verified="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
if [[ "$gpu_verified" != "$gpu" ]]; then
    printf 'Physical GPU UUID verification failed.\n' >&2
    exit 1
fi

exec 9>"logs/$gpu.lock"
flock -n 9
busy="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "$busy" ]]; then
    printf 'GPU %s contains existing compute PIDs %s\n' "$gpu" "$busy" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
log="$(mktemp "$PWD/logs/$mode.$(date +%Y%m%d-%H%M%S).XXXXXXXX.log")"
printf 'PID %s  %s\n' "$$" "$log"
exec >"$log" 2>&1
printf 'Started %s on %s, PID %s, %s, GPU %s\n' "$(date -Iseconds)" "$(hostname)" "$$" "$mode" "$gpu"

if [[ "$mode" == preflight ]]; then
    "$py" -B prepare_v4.py
fi
if [[ "$mode" == preflight || "$mode" == smoke ]]; then
    "$py" -B run_v4.py --arms hybrid_to_multiscale_l2 --max-steps 1 --output-dir results/smoke_hybrid
    "$py" -B compare_v4.py --partial --input-dirs results/smoke_hybrid --output-dir figures/smoke_hybrid
    printf '%s  Preflight and smoke comparison complete.\n' "$(date -Iseconds)"
elif [[ "$mode" == arm ]]; then
    "$py" -B run_v4.py --arms "$arm"
else
    "$py" -B run_v4.py
    "$py" -B compare_v4.py
fi
