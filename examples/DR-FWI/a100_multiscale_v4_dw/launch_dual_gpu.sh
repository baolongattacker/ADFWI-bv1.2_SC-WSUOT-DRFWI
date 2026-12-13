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
gpu0="${DW_GPU0_UUID:?Set DW_GPU0_UUID for L2 and WS}"
gpu1="${DW_GPU1_UUID:?Set DW_GPU1_UUID for Hybrid}"
[[ "$gpu0" == GPU-* && "$gpu1" == GPU-* && "$gpu0" != "$gpu1" ]]
CUDA_VISIBLE_DEVICES= "$dw_py" -B - <<'PY'
from common import ROOT, validated_manifest, read_json
_, fingerprint, _ = validated_manifest()
result = read_json(ROOT / "results/dw_s7_smoke/assessment.json")
if not result["passed"] or result["manifest_sha256"] != fingerprint:
    raise SystemExit("DW-S7 未通过正式反演门禁")
PY
for dir in results/{l2,ws,hybrid}_to_multiscale_l2 figures/formal; do
    [[ ! -e "$dir" ]] || { printf 'Output exists: %s\n' "$dir" >&2; exit 1; }
done
exec 8>"logs/$gpu0.lock" 9>"logs/$gpu1.lock"
flock -n 8
flock -n 9
for gpu in "$gpu0" "$gpu1"; do
    [[ "$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" == "0, 0" ]]
    [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]
done
logdir="$(mktemp -d "$PWD/logs/formal.XXXXXXXX")"
printf 'Supervisor PID %s, logs %s\n' "$$" "$logdir"
CUDA_VISIBLE_DEVICES="$gpu0" "$dw_py" -B run_v4_dw.py --arms l2_to_multiscale_l2 ws_to_multiscale_l2 >"$logdir/gpu0.log" 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES="$gpu1" "$dw_py" -B run_v4_dw.py --arms hybrid_to_multiscale_l2 >"$logdir/gpu1.log" 2>&1 &
pid1=$!
code=0
wait "$pid0" || code=1
wait "$pid1" || code=1
if ((code)); then exit "$code"; fi
CUDA_VISIBLE_DEVICES= "$AUX_PY" -B compare_v4_dw.py >"$logdir/compare.log" 2>&1
