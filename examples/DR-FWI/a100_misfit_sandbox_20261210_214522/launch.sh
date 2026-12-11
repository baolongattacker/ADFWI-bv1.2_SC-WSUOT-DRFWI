#!/usr/bin/env bash
set -euo pipefail
allow_shared=false
resume_frozen=false
for option in "$@"; do
    case "$option" in
        --allow-shared-gpu) allow_shared=true ;;
        --resume-frozen) resume_frozen=true ;;
        *) printf 'Usage: %s [--allow-shared-gpu] [--resume-frozen]\n' "$0" >&2; exit 2 ;;
    esac
done
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
sandbox_dir="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$sandbox_dir/logs/matplotlib"
export TMPDIR="$sandbox_dir/logs"
export TZ=Asia/Shanghai
sandbox_bootstrap=/home1/jiangdx/.conda/envs/adfwi/bin/python
mapfile -t gpu_config < <("$sandbox_bootstrap" -c 'import json; cfg=json.load(open("config.json"))["gpu"]; print(cfg["physical_index"], cfg["uuid"], cfg["python"], sep="\n")')
gpu_index="${gpu_config[0]}"
gpu_uuid="${gpu_config[1]}"
sandbox_python="${gpu_config[2]}"
binding="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid,name --format=csv,noheader)"
if [[ "$binding" != "$gpu_uuid, NVIDIA A100"* ]]; then
    printf 'GPU %s does not match the configured A100 (%s)\n' "$gpu_index" "$binding" >&2
    exit 1
fi
compute_pids="$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "$compute_pids" && "$allow_shared" == false ]]; then
    printf 'GPU %s (%s) has active compute PID(s): %s\n' "$gpu_index" "$gpu_uuid" "$compute_pids" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export SANDBOX_LAUNCH_PID="$$"
pid_file=logs/run.pid
if [[ "$resume_frozen" == true ]]; then
    prior_pid="$("$sandbox_python" -c 'import json; from pathlib import Path; status=json.loads(Path("logs/status.json").read_text(encoding="utf-8")); assert status["phase"] == "failed"; print(int(status["pid"]))')"
    if kill -0 "$prior_pid" 2>/dev/null; then
        printf 'Previous PID %s is still alive\n' "$prior_pid" >&2
        exit 1
    fi
    pid_file="logs/run_resume_after_${prior_pid}.pid"
    export SANDBOX_RESUME_FROZEN=1
fi
# 原子创建 PID 文件，防止第二个进程写同一实验目录。
(set -o noclobber; printf '%s\n' "$$" > "$pid_file")
exec >> logs/run.log 2>&1
printf 'Started at %s with PID %s, GPU %s (%s)\n' "$(date -Iseconds)" "$$" "$gpu_index" "$gpu_uuid"
printf 'Shared GPU authorized: %s. Compute PIDs already present: %s. Resume frozen data: %s\n' "$allow_shared" "${compute_pids:-none}" "$resume_frozen"
exec "$sandbox_python" -u "$sandbox_dir/run_sandbox.py"
