#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p logs
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID MPLBACKEND=Agg MPLCONFIGDIR="$PWD/logs/matplotlib"
export TZ=Asia/Shanghai
dw_py="${DW_PY:-/polaris/opt/apps/anaconda3/envs/deepwave/bin/python}"
export AUX_PY="${AUX_PY:-/home1/jiangdx/.conda/envs/adfwi/bin/python}"
gpu="${DW_GPU_UUID:?Set DW_GPU_UUID to an idle physical A10 UUID}"
[[ "$gpu" == GPU-* ]]
exec 9>"logs/$gpu.lock"
flock -n 9
[[ "$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" == "0, 0" ]]
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]
[[ ! -e frozen && ! -e results/dw_s7_smoke && ! -e figures/dw_s7_smoke ]]
mkdir -p results/dw_s7_smoke
phase="unit_tests"
status_file="results/dw_s7_smoke/job_status.json"

on_exit() {
    code="$?"
    "$dw_py" -B -c 'import sys; from pathlib import Path; from common import save_json; from datetime import datetime; code=int(sys.argv[3]); save_json(Path(sys.argv[1]), {"phase": sys.argv[2], "exit_code": code, "status": "completed" if code == 0 else "stopped", "updated_at": datetime.now().astimezone().isoformat()})' \
        "$status_file" "$phase" "$code"
}
mark() {
    phase="$1"
    "$dw_py" -B -c 'import sys; from pathlib import Path; from common import save_json; from datetime import datetime; save_json(Path(sys.argv[1]), {"phase": sys.argv[2], "status": "running", "pid": int(sys.argv[3]), "gpu_uuid": sys.argv[4], "updated_at": datetime.now().astimezone().isoformat()})' \
        "$status_file" "$phase" "$$" "$gpu"
}
trap on_exit EXIT
mark unit_tests
CUDA_VISIBLE_DEVICES= "$dw_py" -B -m unittest -v test_v4_dw
export CUDA_VISIBLE_DEVICES="$gpu"
mark prepare
"$dw_py" -B prepare_v4_dw.py
smoke="results/dw_s7_smoke"
hybrid="$smoke/hybrid_to_multiscale_l2"
l2="$smoke/l2_to_multiscale_l2"
mark hybrid_10
"$dw_py" -B run_v4_dw.py --arms hybrid_to_multiscale_l2 --max-steps 10 --output-dir "$hybrid"
mark l2_3
"$dw_py" -B run_v4_dw.py --arms l2_to_multiscale_l2 --max-steps 3 --output-dir "$l2"
mark compare
CUDA_VISIBLE_DEVICES= "$AUX_PY" -B compare_v4_dw.py --partial --input-dirs "$l2" "$hybrid" --output-dir figures/dw_s7_smoke
mark assessment
CUDA_VISIBLE_DEVICES= "$dw_py" -B assess_s7.py "$smoke" figures/dw_s7_smoke
