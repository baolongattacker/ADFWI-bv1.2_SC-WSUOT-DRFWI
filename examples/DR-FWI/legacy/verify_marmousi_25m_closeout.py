"""25 m 双频封板验收，复用厚参考波形并按正式偏移窗重算原始 Vp 梯度。"""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from marmousi_working_window_common import (
    BOTTOM_PROBES, PROBE_RADIUS_M, build_stage_window, extended_region_masks,
    gate_region_masks, gradient_metrics, wave_qc_with_weak_guard,
)
from run_sc_wsuot_small import save_json, save_npz, sha256
from verify_marmousi_boundary_and_cross_grid import propagation_config
from verify_ws_duot_floor_and_window import (
    ARCHIVE, backprop_adjoints, compute_adjoints_on_pressures, forward_pressure,
)


BANDS = ((5, 112), (3, 96))
FLOOR = ("decoupled_1e-3", 1e-3, 1e-6)


def check_archive(previous):
    """核对冻结输入和历史验收实现指纹，返回文件指纹与厚参考配置。"""
    checks, summaries = {}, {}
    for high, _ in BANDS:
        band = previous / f"band_{high}hz"
        source = band / "summary.json"
        q = json.loads(source.read_text())
        if not q["gates"]["thick_reference_passed"] or q["high_hz"] != high:
            raise ValueError(f"{high} Hz 厚参考归档不符合当前频带")
        summaries[high] = q
        for p, expected in q["file_sha256"].items():
            if p not in checks:
                checks[p] = sha256(Path(p))
            if checks[p] != expected:
                raise ValueError(f"冻结数据或共用实现指纹不符: {p}")
        for path in (source, band / "phase3_window_and_duration.json", ARCHIVE / f"coarse/reference_{high}.npz"):
            checks[str(path)] = sha256(path)
    path = previous / "band_5hz/reference_5_start_288.npz"
    checks[str(path)] = sha256(path)
    return checks, summaries


def verify_band(case, high, cells, previous, source_summary, cfg, device, out, identity):
    """在 [500, 12000) m 测波形、梯度、探测球和跨网格残余，同一目标对比 10/12 s。"""
    dt = cfg["dt_s"]
    t, offsets, shots = case["t"], case["offset"], case["shot_m"]
    pulse, obs = case[f"pulse_{high}"], case[f"obs_{high}"]
    nt10, nt12 = int(np.searchsorted(t, 10., side="right")), len(t)
    taper, mask, weights = build_stage_window(t, offsets, shots, obs)
    mask &= (offsets >= 500.)
    np.testing.assert_array_equal(taper[:, t >= 10.], 0.)
    if not mask.any(axis=1).all():
        raise ValueError("正式偏移窗中至少一炮没有有效道")
    ref_cells = source_summary["ref_start_cells"]
    with np.load(ARCHIVE / f"coarse/reference_{high}.npz") as data:
        reference = dict(truth=data["truth"], start=data["start"])
    ref_start_overlap = None
    ref_gate = source_summary["gates"]["thick_reference_passed"]
    if high == 5:
        with np.load(previous / f"band_5hz/reference_5_start_{ref_cells}.npz") as data:
            thick_start = data["start"]
        ref_start_overlap = wave_qc_with_weak_guard(t, offsets, shots, mask, taper,
                                                   reference["start"], thick_start, .0025)
        ref_gate = ref_gate and ref_start_overlap["passed_guarded"]["lt12"]
        reference["start"] = thick_start
    status = out.parent / "run_status.json"
    tag = dict(identity, high_hz=high, cells=cells)
    save_json(status, dict(tag, state="running", phase="waveform"))
    print(f"[波形] {high} Hz，{cells} 格，偏移 [500, 12000) m", flush=True)
    candidate = {key: forward_pressure(case, case[field], pulse, cfg, cells, device)
                 for key, field in (("truth", "vp"), ("start", "start"))}
    waveform = {k: wave_qc_with_weak_guard(t, offsets, shots, mask, taper, candidate[k], p, .01)
                for k, p in reference.items()}
    wave_gate = all(q["passed_guarded"]["lt12"] for q in waveform.values())
    save_json(out / "waveform.json", dict(candidate=waveform, thick_reference_passed=ref_gate,
              start_reference_224_vs_288=ref_start_overlap, waveform_passed=wave_gate))
    print(f"[波形] {high} Hz 完成，波形通过={wave_gate}。开始重算受限偏移梯度", flush=True)

    grads, diagnostics = {}, {}
    jobs = (("reference_10", reference["start"], case["start"], ref_cells, nt10),
            ("candidate_10", candidate["start"], case["start"], cells, nt10),
            ("candidate_12", candidate["start"], case["start"], cells, nt12),
            ("cross_grid_10", candidate["truth"], case["vp"], cells, nt10))
    for stage, pressure, model_vp, thickness, nt in jobs:
        save_json(status, dict(tag, state="running", phase=stage))
        print(f"[梯度] {high} Hz {stage}，边界 {thickness} 格", flush=True)
        adjoints = compute_adjoints_on_pressures(pressure, obs, taper, mask, weights, dt, high,
                                                 nt, nt12, (FLOOR,), device)
        grads[stage] = backprop_adjoints(case, model_vp, pulse, cfg, thickness,
                                        {k: v["adjoint"] for k, v in adjoints.items()}, device)
        diagnostics[stage] = {k: dict(loss=v["loss"], sinkhorn=v["sinkhorn"]) for k, v in adjoints.items()}
        save_npz(out / f"{stage}_gradients.npz", **grads[stage])

    gate_masks = gate_region_masks(case["x"], case["z"])
    regions = extended_region_masks(case["x"], case["z"])
    ws_key = FLOOR[0]
    boundary, duration, residual = {}, {}, {}
    for key in ("l2", ws_key):
        g0 = grads["candidate_10"][key]
        boundary[key] = gradient_metrics(g0, grads["reference_10"][key], gate_masks)
        duration[key] = gradient_metrics(g0, grads["candidate_12"][key], gate_masks)
        residual[key] = {}
        for name, keep in regions.items():
            a, b = grads["cross_grid_10"][key][keep], g0[keep]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            dot = float(a @ b)
            residual[key][name] = dict(cross_norm=na, start_norm=nb,
                                       norm_ratio=na/nb if nb > 1e-30 else None,
                                       cosine=dot/(na*nb) if na*nb > 1e-30 else None,
                                       signed_projection=dot/(nb*nb) if nb > 1e-30 else None)

    probes = {}
    x, z = np.meshgrid(case["x"], case["z"])
    for name, (cx, cz) in BOTTOM_PROBES.items():
        distance = np.minimum(np.hypot(x-cx, z-cz)/PROBE_RADIUS_M, 1.)
        direction = case["start"] * (.5*(1.+np.cos(np.pi*distance))).astype(np.float32)
        ref = float(np.sum(grads["reference_10"][ws_key]*direction))
        val = float(np.sum(grads["candidate_10"][ws_key]*direction))
        probes[name] = dict(reference=ref, candidate=val,
                            relative_difference=abs(val-ref)/abs(ref) if abs(ref) > 1e-30 else None)
    # 逐道扫描可直接复用：同一波形、时窗、floor 与支撑域，四条扫描道全部保留。
    old_scan = previous / f"band_{high}hz/phase3_window_and_duration.json"
    scans = json.loads(old_scan.read_text())["cycle_skip_10s_window"]
    scan_kept = all(np.any(mask[shots == row["shot_m"]] & (offsets[shots == row["shot_m"]] == row["offset_m"]))
                    for row in scans["traces"].values())
    scan_pass = scan_kept and scans["summary_by_config"][ws_key]["all_traces_passed"]
    gates = dict(thick_reference_passed=ref_gate, waveform_passed=wave_gate,
                 boundary_gradient_passed=all(r["passed"] for q in boundary.values() for r in q.values()),
                 duration_gradient_passed=all(r["passed"] for q in duration.values() for r in q.values()),
                 archived_trace_scan_passed=scan_pass)
    result = dict(high_hz=high, cells=cells, start_reference_cells=ref_cells,
                  active_traces_per_shot=mask.sum(axis=1).tolist(),
                  gates=gates, verification_passed=all(gates.values()),
                  boundary_gradient=boundary, duration_gradient=duration,
                  ws_deep_probes=probes, cross_grid_residual=residual,
                  adjoint_diagnostics=diagnostics)
    save_json(out / "summary.json", result)
    print(f"[完成] {high} Hz，验收通过={result['verification_passed']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    previous = args.previous.resolve()
    if args.check_inputs:
        check_archive(previous)
        print("3/5 Hz 冻结输入、共用实现指纹及厚参考归档检查通过", flush=True)
        return
    if args.out is None:
        parser.error("运行时需用 --out 指定新目录")
    out = args.out.resolve()
    out.mkdir(parents=True)
    status = out / "run_status.json"
    identity = dict(pid=os.getpid(), host=os.uname().nodename, device=args.device,
                    visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    started = time.monotonic()
    try:
        save_json(status, dict(identity, state="running", phase="load_archive"))
        torch.cuda.set_device(args.device)
        torch.set_num_threads(2)
        fingerprints, summaries = check_archive(previous)
        with np.load(ARCHIVE / "coarse_inputs.npz") as data:
            case = {k: data[k] for k in ("vp", "rho", "start", "x", "z", "t", "source_x", "receiver_x",
                                         "shot_m", "offset", "pulse_3", "pulse_5", "obs_3", "obs_5")}
        cfg = propagation_config(case)
        save_json(out / "recipe.json", dict(previous=str(previous), fingerprints=fingerprints,
                  code_sha256=sha256(Path(__file__)), bands_hz_and_cells=BANDS, cfg=cfg,
                  offset_m=[500, 12000], offset_upper_exclusive=True,
                  taper_s=[8.5, 10.], support_nt=len(case["t"]), source_shift_s=0.,
                  amplitude_floor=FLOOR[1], mass_floor=FLOOR[2],
                  torch=torch.__version__, cuda=torch.version.cuda))
        results = {}
        for high, cells in BANDS:
            band = out / f"band_{high}hz"
            band.mkdir()
            result = verify_band(case, high, cells, previous, summaries[high], cfg, args.device, band, identity)
            results[str(high)] = {k: result[k] for k in ("cells", "gates", "verification_passed")}
            save_json(out / "summary.json", dict(bands=results))
        passed = all(q["verification_passed"] for q in results.values())
        save_json(out / "summary.json", dict(bands=results, verification_passed=passed))
        save_json(status, dict(identity, state="completed", verification_passed=passed,
                               elapsed_s=time.monotonic()-started))
    except Exception:
        save_json(status, dict(identity, state="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
