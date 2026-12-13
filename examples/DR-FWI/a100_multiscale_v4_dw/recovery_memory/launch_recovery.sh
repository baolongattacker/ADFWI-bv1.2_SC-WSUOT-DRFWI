#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID MPLBACKEND=Agg MPLCONFIGDIR="$PWD/logs/matplotlib"
export TZ=Asia/Shanghai
dw_py="${DW_PY:-/polaris/opt/apps/anaconda3/envs/deepwave/bin/python}"
aux_py="${AUX_PY:-/home1/jiangdx/.conda/envs/adfwi/bin/python}"
export AUX_PY="$aux_py"
gpu0="${DW_GPU0_UUID:?Set DW_GPU0_UUID to the idle card for L2 and Hybrid}"
gpu1="${DW_GPU1_UUID:?Set DW_GPU1_UUID to the idle card for WS}"
[[ "$gpu0" == GPU-* && "$gpu1" == GPU-* && "$gpu0" != "$gpu1" ]]
run="results/formal_memory_fix"
figures="figures/formal"
logdir="$(mktemp -d "$PWD/logs/recovery.XXXXXXXX")"
printf 'Supervisor PID %s, logs %s\n' "$$" "$logdir"
segments="$(CUDA_VISIBLE_DEVICES= "$dw_py" -B recovery_memory/verify_preflight.py "$logdir/recovery_manifest.json")"
printf 'Initial checkpoint segments %s\n' "$segments"
[[ ! -e "$run" && ! -e "$figures" && ! -e results/comparison_summary.json ]]
exec 8>"logs/$gpu0.lock" 9>"logs/$gpu1.lock"
flock -n 8
flock -n 9
for gpu in "$gpu0" "$gpu1"; do
    [[ "$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" == "0, 0" ]]
    [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]
done

run_arm() {
    local arm="$1"
    local original_checkpoint="${2:-}"
    local output="$run/$arm"
    local checkpoint
    local -a resume=()
    if [[ -n "$original_checkpoint" ]]; then resume=(--resume "$original_checkpoint"); fi
    if ! "$dw_py" -B recovery_memory/run_v4_dw.py --arms "$arm" --batch-size 12 \
        --checkpoint-segments "$segments" "${resume[@]}" --output-dir "$output"; then
        # 仅响应 16 段的显存硬门禁。保留原尝试，在新目录以 32 段从最近落盘状态重启。
        checkpoint="$("$dw_py" -B recovery_memory/memory_retry.py "$output")" || return 1
        resume=()
        if [[ -n "$checkpoint" ]]; then resume=(--resume "$checkpoint"); fi
        output="$run/${arm}_retry_seg32"
        printf '%s stopped at memory gate; retrying with 32 segments from %s\n' "$arm" "${checkpoint:-start}"
        "$dw_py" -B recovery_memory/run_v4_dw.py --arms "$arm" --batch-size 12 \
            --checkpoint-segments 32 "${resume[@]}" --output-dir "$output" || return "$?"
    fi
    printf '%s\n' "$output" > "$logdir/$arm.output"
}

gpu0_sequence() {
    export CUDA_VISIBLE_DEVICES="$gpu0"
    for arm in l2_to_multiscale_l2 hybrid_to_multiscale_l2; do
        run_arm "$arm" "results/$arm/checkpoints/step_0070.pt" || return "$?"
    done
}

gpu0_sequence > "$logdir/gpu0.log" 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES="$gpu1" run_arm ws_to_multiscale_l2 > "$logdir/gpu1.log" 2>&1 &
pid1=$!
printf 'GPU 0 sequence PID %s, GPU 1 launcher PID %s\n' "$pid0" "$pid1"

code0=0
code1=0
wait "$pid0" || code0="$?"
wait "$pid1" || code1="$?"
printf 'GPU 0 exit %s, GPU 1 exit %s\n' "$code0" "$code1"
if ((code0 || code1)); then exit 1; fi

inputs=()
for arm in l2_to_multiscale_l2 ws_to_multiscale_l2 hybrid_to_multiscale_l2; do
    inputs+=("$(cat "$logdir/$arm.output")")
done
CUDA_VISIBLE_DEVICES= "$aux_py" -B compare_v4_dw.py --input-dirs "${inputs[@]}" \
    --output-dir "$figures" > "$logdir/compare.log" 2>&1
printf 'Three arms and final figures completed at %s\n' "$(date -Iseconds)"
