"""单卡验收 Step 1 的整批波形失配、梯度精度、耗时与显存。"""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from common_s1a import BAND_8P5_PATH, BAND_15_PATH, DT_S, REPO_ROOT, sha256, shift_trace
from workflow.model_loss import _build_ws_misfit, resolve_ws_params


SHAPE = (12, 5501, 151)
SHIFT_S = 0.02
AMPLITUDE = 0.98
GRADIENT_LIMIT = 1e-4
BASELINE = dict(tolerance=1e-5, relative_tolerance=False, cache_observed=False,
                chunk_size=128, symmetric_self=False)
SAFE = dict(tolerance=1e-5, relative_tolerance=True, cache_observed=True,
            chunk_size=1024, symmetric_self=True)
CONFIGS = {
    "baseline": BASELINE,
    "v2_safe": SAFE,
    "v2_tight_probe": dict(SAFE, tolerance=3e-6),
    "per_band_matched": dict(SAFE, per_band_matched=True, rho_ref=0.035),
}
GOLD = dict(BASELINE, relative_tolerance=True, tolerance=1e-9)


def timed_call(loss, syn, obs, *, backward):
    """同步计时整批压力失配，返回波形梯度与 CUDA 已分配峰值增量（字节）。"""
    device = syn.device
    x = syn.detach().requires_grad_(backward)
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.set_grad_enabled(backward):
        value = loss(x, obs)
        grad = torch.autograd.grad(value, x)[0] if backward else None
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak_increment = torch.cuda.max_memory_allocated(device) - allocated
    finite = bool(torch.isfinite(value)) and (grad is None or bool(torch.isfinite(grad).all()))
    if not finite:
        raise FloatingPointError("全批 loss 或波形梯度非有限")
    return dict(seconds=elapsed, allocated_before_bytes=allocated,
                peak_allocated_increment_bytes=peak_increment,
                loss=float(value.detach()), max_iterations=loss.last_iterations,
                max_residual_s2=loss.last_residual,
                max_relative_residual=loss.last_relative_residual), grad


def run_case(name, band, options, syn, obs, gold_grad=None):
    """以相同压力和掩码完成冷启动及热缓存测量，记录任何求解失败。"""
    params = resolve_ws_params(DT_S, SHAPE[1], band, options)
    row = dict(dtype=str(syn.dtype), options=options, resolved_parameters=params, status="failed")
    phase = "construct"
    try:
        loss = _build_ws_misfit(DT_S, SHAPE[1], band, None, options)
        phase = "cold_forward_backward"
        row[phase], grad = timed_call(loss, syn, obs, backward=True)
        if gold_grad is not None:
            # 同一波形目标下以 FP64 计算相对 L2；独立标定另有自己的目标。
            row["gradient_relative_l2_vs_fp64"] = float((grad.double() - gold_grad).norm() / gold_grad.norm())
        if name != "fp64_gold":
            del grad
            phase = "warm_forward"
            row[phase], _ = timed_call(loss, syn, obs, backward=False)
            phase = "warm_forward_backward"
            row[phase], _ = timed_call(loss, syn, obs, backward=True)
        row["status"] = "ok"
        return row, grad if name == "fp64_gold" else None
    except (RuntimeError, FloatingPointError) as error:
        row.update(failed_phase=phase, error=str(error))
        return row, None


def verify_band(path, high_hz, device):
    """读取冻结训练炮的前 12 炮，构造同一 FP64 微扰后比较两种精度。"""
    band = [2.5, high_hz]
    with np.load(path) as archive:
        pressures = archive["obs"][:SHAPE[0]]
    if pressures.shape != SHAPE or np.count_nonzero(np.max(abs(pressures), axis=1)) != SHAPE[0] * SHAPE[2]:
        raise ValueError(f"{path.name} 必须包含完整的 {SHAPE} 非零观测道")
    obs64 = torch.as_tensor(pressures, device=device, dtype=torch.float64)
    syn64 = AMPLITUDE * shift_trace(obs64.transpose(1, 2), SHIFT_S).transpose(1, 2).contiguous()
    syn32, obs32 = syn64.float(), obs64.float()
    baseline_params = resolve_ws_params(DT_S, SHAPE[1], band)
    row = dict(path=str(path), sha256=sha256(path), band_hz=band, shape=SHAPE,
               active_trace_frequency_rows=SHAPE[0] * SHAPE[2] * len(baseline_params["frequencies"]),
               configurations={})
    cases = row["configurations"]
    cases["fp64_gold"], gold_grad = run_case("fp64_gold", band, GOLD, syn64, obs64)
    print(f"{path.name} fp64_gold {cases['fp64_gold']['status']}", flush=True)
    del syn64, obs64
    for name, options in CONFIGS.items():
        reference = None if name == "per_band_matched" else gold_grad
        cases[name], _ = run_case(name, band, options, syn32, obs32, reference)
        print(f"{path.name} {name} {cases[name]['status']}", flush=True)

    for name, case in cases.items():
        phases = ("cold_forward_backward", "warm_forward", "warm_forward_backward")
        iterations = [case[phase]["max_iterations"] for phase in phases if phase in case]
        case["max_iterations"] = max(iterations, default=None)
        if name != "fp64_gold":
            case["speedup_vs_baseline"] = {
                phase: cases["baseline"][phase]["seconds"] / case[phase]["seconds"]
                for phase in phases if phase in case and phase in cases["baseline"]
            }
    safe = cases["v2_safe"]
    row["v2_safe_passed"] = (
        safe["status"] == "ok"
        and safe.get("gradient_relative_l2_vs_fp64", float("inf")) < GRADIENT_LIMIT
        and all(safe["speedup_vs_baseline"].get(phase, 0.0) > 1.0
                for phase in ("warm_forward", "warm_forward_backward"))
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("results") / "step1_upgrade_verification.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"报告已存在，请为新一次验收指定输出路径：{args.output}")
    device = torch.device(args.device)
    if device.type != "cuda" or "A10" not in torch.cuda.get_device_name(device):
        parser.error("整批验收需使用单张 NVIDIA A10")
    source_paths = ("ADFWI/fwi/misfit/ws_duot.py", "examples/DR-FWI/workflow/config.py",
                    "examples/DR-FWI/workflow/model_loss.py", "examples/DR-FWI/workflow/engine.py",
                    str(Path(__file__).resolve().relative_to(REPO_ROOT)))
    report = dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        source_sha256={path: sha256(REPO_ROOT / path) for path in source_paths},
        host=platform.node(), python=platform.python_version(), torch=torch.__version__,
        cuda=torch.version.cuda, numpy=np.__version__, device=str(device),
        gpu=torch.cuda.get_device_name(device), gpu_uuid=str(torch.cuda.get_device_properties(device).uuid),
        dt_s=DT_S, shot_indices=list(range(SHAPE[0])),
        input=dict(observation="frozen obs", synthetic="circular Fourier shift of obs",
                   shift_s=SHIFT_S, amplitude_factor=AMPLITUDE),
        measurement=dict(samples_per_phase=1, warm_cache="after one full forward+backward",
                         forward="no_grad", memory="peak CUDA allocated minus pre-call allocated"),
        v2_safe_gradient_relative_l2_limit=GRADIENT_LIMIT,
        bands={
            "band_8p5": verify_band(BAND_8P5_PATH, 8.5, device),
            "band_15": verify_band(BAND_15_PATH, 15.0, device),
        },
    )
    report["v2_safe_passed"] = all(row["v2_safe_passed"] for row in report["bands"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(f"{args.output}  v2_safe_passed={report['v2_safe_passed']}", flush=True)
    return 0 if report["v2_safe_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
