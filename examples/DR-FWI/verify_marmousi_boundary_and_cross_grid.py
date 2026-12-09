"""25 m Marmousi-2 吸收边界与跨网格残余诊断。单位为 m、s、m/s、kg/m³。"""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import correlate, correlation_lags, resample_poly
import torch

from verify_ws_duot_floor_and_window import (
    ARCHIVE, FLOOR_CONFIGS, REPO, backprop_adjoints, compute_adjoints_on_pressures,
    forward_pressure, peak_frequency,
)
from marmousi_working_window_common import (
    BOTTOM_PROBES, PROBE_RADIUS_M, build_stage_window, extended_region_masks,
    gate_region_masks, gradient_metrics, wave_qc_with_weak_guard,
)
from run_sc_wsuot_small import save_json, save_npz, sha256
from verify_marmousi_working_window import filter_band


CELLS = (64, 80, 96)
OFFSET_MINS_M = (0, 500, 1000)
FLOORS = tuple(spec for spec in FLOOR_CONFIGS if spec[0] in ("decoupled_1e-3", "decoupled_3e-3"))


def propagation_config(case):
    """按冻结坐标返回现有声学正演配置，炮检相对顶面深度为 75 m。"""
    dx = float(case["x"][1] - case["x"][0])
    nz, nx = case["vp"].shape
    return dict(nx=nx, nz=nz, dx_m=dx, dz_m=dx, dt_s=float(case["t"][1] - case["t"][0]),
                acquisition_z=round(75 / dx), source_f0_hz=6., free_surface=False,
                abc_type="split_pml", vp_bound_m_s=[1000., 4800.])


def load_frozen(high, previous):
    """读取并核对冻结模型、子波、历史厚参考和梯度，不触发正演。"""
    frozen = json.loads((ARCHIVE / "frozen_config.json").read_text())
    summary = json.loads((previous / "summary.json").read_text())
    paths = {Path(p): h for p, h in summary["file_sha256"].items()}
    for label in ("coarse", "fine"):
        paths[ARCHIVE / f"{label}_inputs.npz"] = frozen["grids"][label]["archive_sha256"]
    for p, fingerprint in paths.items():
        if sha256(p) != fingerprint:
            raise ValueError(f"归档或共用实现指纹不符: {p}")
    ref_path = ARCHIVE / f"coarse/reference_{high}.npz"
    grad_path = previous / "phase3_gradients_10s.npz"
    cross_path = previous / "phase4_cross_grid_gradients.npz"
    p48_path = previous / f"cand_48_{high}hz.npz"
    with np.load(ARCHIVE / "coarse_inputs.npz") as arc:
        case = {k: arc[k] for k in ("vp", "rho", "start", "x", "z", "t", "source_x", "receiver_x",
                                    "shot_m", "receiver_m", "offset", f"pulse_{high}", f"obs_{high}")}
    with np.load(ARCHIVE / "fine_inputs.npz") as arc:
        fine = {k: arc[k] for k in ("vp", "x", "z", "t", "source_x", "receiver_x",
                                    "shot_m", "receiver_m", "pulse_11")}
    np.testing.assert_array_equal(fine["t"][::2], case["t"])
    for grid in (case, fine):
        for field in ("source", "receiver"):
            positions = grid["shot_m"] if field == "source" else grid["receiver_m"]
            np.testing.assert_array_equal(grid["x"][grid[f"{field}_x"]], positions)
            np.testing.assert_array_equal(positions, case["shot_m" if field == "source" else "receiver_m"])
    fine["pulse"] = filter_band(fine["pulse_11"], high, 0)
    # 复核冻结降采样与点源面积缩放，均匀介质对照使用同一炮源定义。
    np.testing.assert_array_equal(resample_poly(fine["pulse"], 1, 2) / 4., case[f"pulse_{high}"])
    with np.load(ref_path) as arc:
        pressures = dict(truth=arc["truth"], start=arc["start"])
    inputs = [ref_path, grad_path, cross_path, p48_path, previous / "summary.json"]
    if summary["ref_start_cells"] == 288:
        p288 = previous / f"reference_{high}_start_288.npz"
        with np.load(p288) as arc:
            pressures["start"] = arc["start"]
        inputs.append(p288)
    if summary["high_hz"] != high or not summary["gates"]["thick_reference_passed"]:
        raise ValueError("同频带厚参考尚未通过")
    with np.load(grad_path) as arc:
        gradients = {k: arc[k] for k in arc.files if k.startswith(("ref10_", "c48_10_"))}
    with np.load(cross_path) as arc:
        cross = dict(arc)
    with np.load(p48_path) as arc:
        p48 = dict(start=arc["start"], cross=arc["truth"])
    paths.update({p: sha256(p) for p in inputs})
    return case, fine, summary, pressures, gradients, cross, p48, frozen, paths


def boundary_scan(case, high, cfg, ref_p, saved_g, taper, mask, weights, nt10, device, out, identity):
    """在两档解耦 floor 下评价 64/80/96 格相对冻结厚参考的波形和梯度。"""
    pulse, obs = case[f"pulse_{high}"], case[f"obs_{high}"]
    masks = gate_region_masks(case["x"], case["z"])
    xx, zz = np.meshgrid(case["x"], case["z"])
    directions = {}
    for name, (cx, cz) in BOTTOM_PROBES.items():
        distance = np.minimum(np.hypot(xx - cx, zz - cz) / PROBE_RADIUS_M, 1.)
        # 与上一轮探测球的物理 Vp 扰动方向一致。用保存的伴随梯度直接求方向导数。
        directions[name] = case["start"] * (0.5 * (1. + np.cos(np.pi * distance))).astype(np.float32)
    results = {}
    p96 = None
    for cells in CELLS:
        save_json(out / "run_status.json", dict(identity, state="running", phase="boundary_scan", cells=cells))
        print(f"[边界] {high} Hz，{cells} 格开始", flush=True)
        p_truth = forward_pressure(case, case["vp"], pulse[:nt10], cfg, cells, device)
        p_start = forward_pressure(case, case["start"], pulse[:nt10], cfg, cells, device)
        wave = {
            label: wave_qc_with_weak_guard(case["t"][:nt10], case["offset"], case["shot_m"],
                                          mask, taper[:, :nt10], p, ref_p[label][:, :nt10], .01)
            for label, p in (("truth", p_truth), ("start", p_start))
        }
        adjoints = compute_adjoints_on_pressures(p_start, obs, taper, mask, weights, cfg["dt_s"],
                                                 high, nt10, len(pulse), FLOORS, device)
        grads = backprop_adjoints(case, case["start"], pulse, cfg, cells,
                                 {k: adjoints[k]["adjoint"] for k, *_ in FLOORS}, device)
        checks = {}
        for key, *_ in FLOORS:
            base_g, candidate_g = saved_g[f"ref10_{key}"], grads[key]
            regions = gradient_metrics(candidate_g, base_g, masks)
            probes = {}
            for name, direction in directions.items():
                values = [float(np.sum(g * direction)) for g in (base_g, saved_g[f"c48_10_{key}"], candidate_g)]
                ref, base_48, value = values
                probes[name] = dict(reference=ref, cells48=base_48, candidate=value,
                                    relative_difference=abs(value-ref) / max(abs(ref), 1e-30))
            checks[key] = dict(regions=regions, gradient_passed=all(r["passed"] for r in regions.values()),
                               bottom_relative_l2_margin=.05-regions["bottom500"]["relative_l2"],
                               directional_derivatives=probes, sinkhorn=adjoints[key]["sinkhorn"])
        results[str(cells)] = dict(waveform=wave, gradients=checks,
                                   waveform_passed=all(q["passed_guarded"]["lt12"] for q in wave.values()))
        save_npz(out / f"boundary_{cells}_gradients.npz", **grads)
        save_json(out / "boundary_scan.json", results)
        print(f"[边界] {cells} 格完成，波形通过={results[str(cells)]['waveform_passed']}", flush=True)
        if cells == CELLS[-1]:
            p96 = p_truth
    return results, p96


def trace_alignment(coarse, fine, t, offsets, expected_time, period):
    """用直达波窗估计亚采样延迟和峰值比。正延迟表示粗网格波形更晚。"""
    rows = []
    dt = float(t[1]-t[0])
    for j, offset in enumerate(offsets):
        win = (t >= expected_time[j] - .8 * period) & (t <= expected_time[j] + 1.2 * period)
        a, b = coarse[win, j].astype(np.float64), fine[win, j].astype(np.float64)
        norm = float(np.linalg.norm(a)*np.linalg.norm(b))
        if norm <= 0.:
            raise ValueError(f"均匀介质直达波窗无有效信号，偏移距 {offset:g} m")
        corr = correlate(a, b, mode="full")
        lags = correlation_lags(len(a), len(b))
        allowed = np.flatnonzero(np.abs(lags * dt) <= .2 * period)
        peak = allowed[np.argmax(corr[allowed])]
        c0, c1, c2 = corr[peak-1:peak+2]
        curvature = c0 - 2*c1 + c2
        fraction = .5*(c0-c2)/curvature if curvature < 0 and peak not in (allowed[0], allowed[-1]) else 0.
        rows.append(dict(offset_m=float(offset), delay_ms=float((lags[peak]+fraction)*dt*1000),
                         peak_amplitude_ratio=float(np.max(np.abs(a))/np.max(np.abs(b))),
                         correlation=float(c1 / norm)))
    return rows


def homogeneous_check(case, fine, high, cfg, device, out):
    """固定均匀 Vp 与密度测时标，只从中心炮的非零近偏移估计子波平移。"""
    vp_m_s, density_kg_m3 = 2500., 2000.
    t = case["t"]
    pulse = case[f"pulse_{high}"]
    period = 1. / peak_frequency(pulse, cfg["dt_s"])
    shot = len(case["shot_m"]) // 2
    coarse_case = dict(case, source_x=case["source_x"][[shot]], rho=np.full_like(case["vp"], density_kg_m3))
    fine_case = dict(fine, source_x=fine["source_x"][[shot]], rho=np.full_like(fine["vp"], density_kg_m3))
    coarse_vp = np.full_like(case["vp"], vp_m_s)
    fine_vp = np.full_like(fine["vp"], vp_m_s)
    # 相同物理边界厚度，均匀模型仅模拟直达波记录前 5 s。
    coarse_nt = int(np.searchsorted(t, 5., side="right"))
    fine_nt = 2*coarse_nt-1
    fine_p = forward_pressure(fine_case, fine_vp, fine["pulse"][:fine_nt],
                              propagation_config(fine), 96, device)
    p_fine = resample_poly(fine_p, 1, 2, axis=1)[0]
    p_coarse = forward_pressure(coarse_case, coarse_vp, pulse[:coarse_nt], cfg, 48, device)[0]
    wanted = (0., 250., 500., 1000., 2000., 5000., 8000.)
    offsets = case["offset"][shot]
    picks = np.isin(offsets, wanted)
    expected = t[np.argmax(np.abs(pulse))] + offsets[picks] / vp_m_s
    time_axis = t[:coarse_nt]
    before = trace_alignment(p_coarse[:, picks], p_fine[:, picks], time_axis, offsets[picks], expected, period)
    calibration_offsets = (500., 1000., 2000.)
    shift_s = float(np.median([row["delay_ms"] for row in before if row["offset_m"] in calibration_offsets]) / 1000.)
    # 固定均匀介质中估计的延迟量，粗网格子波提前相同时间。保留面积缩放与振幅定义。
    shifted = np.interp(t+shift_s, t, pulse, left=0., right=0.).astype(np.float32)
    p_aligned = forward_pressure(coarse_case, coarse_vp, shifted[:coarse_nt], cfg, 48, device)[0]
    after = trace_alignment(p_aligned[:, picks], p_fine[:, picks], time_axis, offsets[picks], expected, period)
    impulse = np.zeros(65, dtype=np.float64)
    impulse[32] = 1.
    reduced = resample_poly(impulse, 1, 2)
    save_json(out / "homogeneous_timing.json", dict(vp_m_s=vp_m_s, rho_kg_m3=density_kg_m3,
              shot_x_m=float(case["shot_m"][shot]), calibration_offsets_m=calibration_offsets,
              applied_source_advance_ms=shift_s*1000, before=before, after=after,
              resample_impulse_expected_index=16, resample_impulse_peak_index=int(np.argmax(reduced))))
    return shifted


def offset_residuals(case, high, cfg, pulses, mask, taper, weights, nt10, selected, saved_g, saved_c,
                     p48, device, out, identity):
    """在 48 格冻结基线上，仅改偏移下限和由均匀介质得到的子波时标。"""
    key = selected[0]
    obs = case[f"obs_{high}"]
    regions = extended_region_masks(case["x"], case["z"])
    configurations = {}
    for timing, pulse in pulses.items():
        print(f"[跨网格] {high} Hz {timing}，配对计算起点与粗化真值梯度", flush=True)
        save_json(out / "run_status.json", dict(identity, state="running", phase="cross_grid_gradients", timing=timing))
        paired = {}
        for role, vp in (("start", case["start"]), ("cross", case["vp"])):
            p = p48[role] if timing == "original" else forward_pressure(case, vp, pulse[:nt10], cfg, 48, device)
            adj = compute_adjoints_on_pressures(p, obs, taper, mask, weights, cfg["dt_s"],
                                               high, nt10, len(pulse), (selected,), device)
            # 目标逐道可加，权重固定。对伴随源屏蔽道等价于重新求对应偏移子集的数据梯度。
            parts = {}
            for minimum in OFFSET_MINS_M:
                if minimum == 0 and timing == "original":
                    continue
                keep = case["offset"] >= minimum
                for loss, item in adj.items():
                    parts[f"{minimum}_{loss}"] = item["adjoint"] * keep[:, None, :]
            paired[role] = backprop_adjoints(case, vp, pulse, cfg, 48, parts, device)
        if timing == "original":
            for loss in ("l2", key):
                paired["start"][f"0_{loss}"] = saved_g[f"c48_10_{loss}"]
                paired["cross"][f"0_{loss}"] = saved_c[f"cross_{loss}"]
        summaries = {}
        for minimum in OFFSET_MINS_M:
            checks = {}
            for loss in ("l2", key):
                name = f"{minimum}_{loss}"
                a, b = paired["cross"][name], paired["start"][name]
                # 这里量化误差梯度的尺度和方向，不应用候选与厚参考的一致性门槛。
                checks[loss] = {}
                for region, keep in regions.items():
                    u, v = a[keep], b[keep]
                    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
                    dot = float(u @ v)
                    checks[loss][region] = dict(cross_norm=nu, start_norm=nv,
                                                norm_ratio=nu/nv if nv > 1e-30 else None,
                                                cosine=dot/(nu*nv) if nu*nv > 1e-30 else None,
                                                signed_projection=dot/(nv*nv) if nv > 1e-30 else None)
            summaries[str(minimum)] = dict(traces=int((mask & (case["offset"] >= minimum)).sum()), results=checks)
        save_npz(out / f"cross_grid_{timing}_gradients.npz",
                 **{f"{role}_{name}": g for role, values in paired.items() for name, g in values.items()})
        configurations[timing] = summaries
        save_json(out / "cross_grid_offset_scan.json", configurations)
    return configurations


def medium_replay(case, fine, high, cfg, p96, aligned, t_window, mask, frozen, device, out):
    """两侧炮做 12.5 m 同粗介质回放，按幅值残差分解网格项与介质项。"""
    ids = [0, len(case["shot_m"])-1]
    fine_z, fine_x = np.meshgrid(fine["z"], fine["x"], indexing="ij")
    axes = (case["z"], case["x"])
    rho = RegularGridInterpolator(axes, case["rho"])((fine_z, fine_x))
    compressibility = 1. / (case["rho"] * case["vp"]**2)
    inv_bulk = RegularGridInterpolator(axes, compressibility)((fine_z, fine_x))
    fine_medium = dict(fine, source_x=fine["source_x"][ids], rho=rho.astype(np.float32))
    coarse_medium = dict(case, source_x=case["source_x"][ids])
    vp = np.sqrt(1. / (rho * inv_bulk)).astype(np.float32)
    nt = int(np.searchsorted(case["t"], 10., side="right"))
    nf = 2*nt-1
    p_fine_coarse_medium = forward_pressure(fine_medium, vp, fine["pulse"][:nf], propagation_config(fine),
                                           frozen["thick_fine_truth_cells"], device)
    p_same_medium = resample_poly(p_fine_coarse_medium, 1, 2, axis=1)
    p_aligned = forward_pressure(coarse_medium, case["vp"], aligned[:nt], cfg, CELLS[-1], device)
    observation = case[f"obs_{high}"][ids, :nt]
    sub_offsets = case["offset"][ids]
    records = {}
    for maximum_time_s in (8., 10.):
        for lo, hi in ((0, 500), (500, 1000), (1000, 10000), (10000, 12000)):
            use = mask[ids, None, :] & (sub_offsets[:, None, :] >= lo) & (sub_offsets[:, None, :] < hi)
            use = use & (case["t"][None, :nt, None] < maximum_time_s)
            obs = (observation * t_window[ids, :nt])[use].astype(np.float64)
            grid = ((p_aligned-p_same_medium) * t_window[ids, :nt])[use].astype(np.float64)
            medium = ((p_same_medium-observation) * t_window[ids, :nt])[use].astype(np.float64)
            unaligned = ((p96[ids]-observation) * t_window[ids, :nt])[use].astype(np.float64)
            norm = float(np.linalg.norm(obs))
            if norm <= 0.:
                raise ValueError(f"粗介质回放的 {lo}–{hi} m 偏移箱无有效观测")
            records[f"0_{maximum_time_s:g}s_{lo}_{hi}m"] = dict(
                unaligned_relative_l2=float(np.linalg.norm(unaligned)/norm),
                aligned_relative_l2=float(np.linalg.norm(grid+medium)/norm),
                same_medium_grid_relative_l2=float(np.linalg.norm(grid)/norm),
                fine_grid_medium_relative_l2=float(np.linalg.norm(medium)/norm),
                signed_energy_cross_term=float(2*(grid @ medium)/norm**2))
    save_json(out / "medium_replay.json", dict(shot_x_m=case["shot_m"][ids].tolist(), bins=records,
              coarse_boundary_cells=CELLS[-1], fine_boundary_cells=frozen["thick_fine_truth_cells"],
              interpretation="网格项仍含边界及离散源误差；介质项包含粗介质的插值表示差异"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high", type=int, choices=(3, 5), required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    previous = args.previous.resolve()
    if args.check_inputs:
        load_frozen(args.high, previous)
        print(f"{args.high} Hz 冻结输入、炮检坐标、子波重采样和归档指纹检查通过", flush=True)
        return
    if args.out is None:
        parser.error("运行时需要 --out 指向新目录")
    out = args.out.resolve()
    out.mkdir(parents=True)
    high, device = args.high, args.device
    started = time.monotonic()
    identity = dict(pid=os.getpid(), host=os.uname().nodename, high_hz=high, device=device,
                    visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        save_json(out / "run_status.json", dict(identity, state="running", phase="load_archive"))
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
        case, fine, summary, ref_p, saved_g, saved_c, p48, frozen, fingerprints = load_frozen(high, previous)
        cfg = propagation_config(case)
        nt10 = int(np.searchsorted(case["t"], 10., side="right"))
        taper, mask, weights = build_stage_window(case["t"], case["offset"], case["shot_m"], case[f"obs_{high}"])
        selected, = (spec for spec in FLOORS if spec[0] == summary["selected_config"]["key"])
        save_json(out / "recipe.json", dict(archive=str(ARCHIVE), previous=str(previous), repo=str(REPO),
                  fingerprints={str(p): h for p, h in fingerprints.items()}, previous_git_head=summary["git_head"],
                  entry_sha256=sha256(Path(__file__)), cfg=cfg, high_hz=high, shot_x_m=case["shot_m"].tolist(),
                  boundary_cells=CELLS, reference_truth_cells=summary["ref_truth_cells"],
                  reference_start_cells=summary["ref_start_cells"], offset_min_m=OFFSET_MINS_M,
                  floors=FLOORS, cross_grid_floor=selected, record_s=10., taper_s=[8.5, 10.],
                  support_nt=len(case["t"]), torch=torch.__version__, cuda=torch.version.cuda))
        save_json(out / "run_status.json", dict(identity, state="running", phase="homogeneous_timing"))
        print(f"[启动] {high} Hz，归档复用核查通过，开始均匀介质正演", flush=True)
        aligned = homogeneous_check(case, fine, high, cfg, device, out)
        scan, p96 = boundary_scan(case, high, cfg, ref_p, saved_g, taper, mask, weights, nt10, device, out, identity)
        del ref_p
        pulses = dict(original=case[f"pulse_{high}"], uniform_aligned=aligned)
        cross = offset_residuals(case, high, cfg, pulses, mask, taper, weights, nt10, selected, saved_g,
                                 saved_c, p48, device, out, identity)
        save_json(out / "run_status.json", dict(identity, state="running", phase="medium_replay"))
        print(f"[跨网格] {high} Hz，开始两侧炮同粗介质回放", flush=True)
        medium_replay(case, fine, high, cfg, p96, aligned, taper, mask, frozen, device, out)
        passing = [dict(cells=int(cells), floor=key)
                   for cells, entry in scan.items() for key, q in entry["gradients"].items()
                   if entry["waveform_passed"] and q["gradient_passed"]]
        elapsed = time.monotonic()-started
        save_json(out / "summary.json", dict(high_hz=high, elapsed_s=elapsed, passing_boundary_candidates=passing,
                  cross_grid_bottom500={timing: {m: {loss: q["bottom500"] for loss, q in row["results"].items()}
                                                        for m, row in scans.items()} for timing, scans in cross.items()}))
        save_json(out / "run_status.json", dict(identity, state="completed", elapsed_s=elapsed))
        print(f"[完成] {high} Hz，{elapsed:.1f} s，波形及梯度通过组合={passing}", flush=True)
    except Exception:
        save_json(out / "run_status.json", dict(identity, state="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
