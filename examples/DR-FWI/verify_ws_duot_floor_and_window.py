"""25 m 全宽 Marmousi-2 的 WS-dUOT amplitude_floor、10 s 平滑时间窗与跨网格残余梯度验证。

严格按七点流程单变量解耦验证：
  Phase 0: 复用冻结 25 m 炮集，恢复弱子窗保护复核波形；5 Hz 补充 288 格起点厚参考收敛检查。
  Phase 1: 保持原 12 s 时间窗不变，独立验证 amplitude_floor ∈ {1e-6, 1e-3, 3e-3}（解耦 mass_floor=1e-6，
           并保留原耦合 mass_floor=None 对照），比较 48 格与厚参考的伴随源差异及物理 Vp 梯度。
  Phase 2: 检验三处深部底部速度扰动灵敏度 + 复用单道时移扫描检验抗周波跳跃能力，选出满足要求的最小 floor。
  Phase 3: 独立验证 8.5->10.0 s 平滑归零时间窗与统一支撑域，明确区分：
           (a) 固定目标函数的边界与 10 s vs 12 s 梯度一致性；
           (b) 不同有效时间窗 (8.5->10.0 s vs 原 12 s) 的物理信息差异。
  Phase 4: 检查 25 m 粗化真值相对 12.5 m 下采样观测的残余梯度，排除跨网格深部非物理更新风险。
  Phase 5: 汇总选定配置的 25 m 正式验收门禁（复用共享模块，确保与未来反演入口口径完全一致）。
"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO))

from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from marmousi_working_window_common import (
    BOTTOM_PROBES,
    PROBE_RADIUS_M,
    build_stage_window,
    compute_loss_vectors,
    extended_region_masks,
    gate_region_masks,
    gradient_metrics,
    make_ws_duot,
    rel_l2_fp64,
    rms_fp64,
    wave_qc_with_weak_guard,
)
from run_sc_wsuot_imaging import make_model, make_propagator, make_survey
from run_sc_wsuot_small import save_json, save_npz, sha256


ARCHIVE = SCRIPT_DIR / "data/marmousi_working_window_qc/steps12-20261208-202326"
CANDIDATE_CELLS = 48
FLOOR_CONFIGS = (
    ("decoupled_1e-6", 1e-6, 1e-6),
    ("decoupled_1e-3", 1e-3, 1e-6),
    ("decoupled_3e-3", 3e-3, 1e-6),
    ("coupled_1e-3", 1e-3, None),
    ("coupled_3e-3", 3e-3, None),
)


def make_op(case, vp, pulse, cfg, cells, device, *, trainable):
    run_cfg = dict(cfg, nt=len(pulse), nabc=cells)
    model = make_model(vp, case["rho"], run_cfg, device, trainable=trainable)
    survey = make_survey(case, run_cfg, pulse)
    op = make_propagator(model, survey, device, config=run_cfg)
    op.record_velocity = False
    return op


def forward_pressure(case, vp, pulse, cfg, cells, device) -> np.ndarray:
    op = make_op(case, vp, pulse, cfg, cells, device, trainable=False)
    with torch.no_grad():
        p = op.forward(checkpoint_segments=0)["p"].cpu().numpy()
    del op
    torch.cuda.empty_cache()
    if not np.isfinite(p).all():
        raise RuntimeError(f"正演压力含非有限值 (cells={cells})")
    return p.astype(np.float32)


def peak_frequency(pulse: np.ndarray, dt: float) -> float:
    freqs = np.fft.rfftfreq(65536, dt)
    power = np.abs(np.fft.rfft(pulse, n=65536)) ** 2
    return float(freqs[int(np.argmax(power))])


def shift_trace_dt(trace: torch.Tensor, delay_s: torch.Tensor, dt: float) -> torch.Tensor:
    """连续线性插值非循环平移（复用 run_sc_wsuot_small.shift_trace 逻辑，显式传入 dt）。"""
    position = torch.arange(trace.numel(), device=trace.device, dtype=trace.dtype) - delay_s / dt
    left = position.floor().long()
    right = left + 1
    next_weight = position - left
    left_val = trace[left.clamp(0, trace.numel() - 1)] * ((left >= 0) & (left < trace.numel()))
    right_val = trace[right.clamp(0, trace.numel() - 1)] * ((right >= 0) & (right < trace.numel()))
    return (1.0 - next_weight) * left_val + next_weight * right_val


def adjoint_diff_stats(adj_cand: np.ndarray, adj_ref: np.ndarray, t: np.ndarray,
                       offsets: np.ndarray, mask: np.ndarray) -> dict:
    """按整体、偏移箱与时间段比较候选与厚参考的伴随源差异（相对 L2、余弦及 RMS 比）。"""
    def stats(a, b):
        a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        na, nb = float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
        cos = float(np.dot(a64, b64) / (na * nb)) if na * nb > 1e-30 else None
        rel = float(np.linalg.norm(a64 - b64) / nb) if nb > 1e-30 else None
        return dict(relative_l2=rel, cosine=cos, rms_cand=rms_fp64(a64), rms_ref=rms_fp64(b64))

    nt = adj_cand.shape[1]
    t_sub = t[:nt]
    ns, nr = mask.shape
    out = dict(all=stats(adj_cand * mask[:, None, :], adj_ref * mask[:, None, :]))
    by_offset = {}
    for label, lo, hi in (("0_5km", 0.0, 5000.0), ("5_10km", 5000.0, 10000.0), ("10_12km", 10000.0, 12000.0)):
        m = mask & (offsets >= lo) & (offsets < hi)
        if not m.any():
            continue
        m3 = np.broadcast_to(m[:, None, :], (ns, nt, nr))
        by_offset[label] = stats(adj_cand[m3], adj_ref[m3])
    by_time = {}
    for label, tlo, thi in (("0_6s", 0.0, 6.0), ("6_8s", 6.0, 8.0), ("8_10s", 8.0, 10.0)):
        ts = (t_sub >= tlo) & (t_sub < thi)
        if not ts.any():
            continue
        m3 = mask[:, None, :] & ts[None, :, None]
        by_time[label] = stats(adj_cand[m3], adj_ref[m3])
    out["by_offset"] = by_offset
    out["by_time"] = by_time
    return out


def compute_adjoints_on_pressures(pressure_np: np.ndarray, obs_np: np.ndarray, taper_np: np.ndarray,
                                  mask_np: np.ndarray, weight_np: np.ndarray, dt: float,
                                  high: int, nt_eval: int, support_nt: int,
                                  floor_specs, device: str):
    """在已缓存压力上批量计算 L2 及多组 WS-dUOT 配置的伴随源（不跑正演）。"""
    syn = torch.as_tensor(pressure_np[:, :nt_eval], device=device)
    obs = torch.as_tensor(obs_np[:, :nt_eval], device=device)
    taper = torch.as_tensor(taper_np[:, :nt_eval], device=device)
    mask = torch.as_tensor(mask_np, device=device)
    weights = torch.as_tensor(weight_np, device=device)

    results = {}
    # L2 adjoint
    leaf = syn.detach().clone().requires_grad_(True)
    syn_w, obs_w = leaf * taper, obs * taper
    energy = (syn_w - obs_w).square().sum(dim=1) * dt
    active = mask & (energy > 0.0)
    l2_vec = torch.where(active, torch.where(active, energy, 1.0).sqrt(), 0.0)
    l2_obj = (l2_vec * weights).sum()
    l2_adj, = torch.autograd.grad(l2_obj, leaf)
    results["l2"] = dict(
        loss=float(l2_obj.detach()),
        adjoint=l2_adj.detach().cpu().numpy(),
        sinkhorn=None,
    )

    # WS-dUOT adjoints
    for name, amp_floor, mass_floor in floor_specs:
        ws, ws_cfg = make_ws_duot(
            dt, support_nt, high,
            trace_mask=mask,
            amplitude_floor=amp_floor,
            mass_floor=mass_floor,
            cache_observed=False,
        )
        leaf = syn.detach().clone().requires_grad_(True)
        _, ws_vec = compute_loss_vectors(leaf, obs, taper, mask, dt, ws, support_nt=support_nt)
        obj = (ws_vec * weights).sum()
        if not torch.isfinite(obj):
            raise RuntimeError(f"WS-dUOT 损失非有限: {name}")
        adj, = torch.autograd.grad(obj, leaf)
        results[name] = dict(
            loss=float(obj.detach()),
            adjoint=adj.detach().cpu().numpy(),
            sinkhorn=dict(iterations=ws.last_iterations, residual_s2=ws.last_residual),
            ws_config=ws_cfg,
        )
    return results


def backprop_adjoints(case, vp: np.ndarray, pulse: np.ndarray, cfg: dict, cells: int,
                      adjoint_map: dict, device: str) -> dict:
    """单次微批正演 + 多组伴随源共享反传，返回每组对应的原始物理 Vp 梯度 [nz, nx]。"""
    max_nt = max(arr.shape[1] for arr in adjoint_map.values())
    batch_size = 1 if cells >= 224 else 2
    ckpt = 128 if cells >= 224 else 64
    op = make_op(case, vp, pulse[:max_nt], cfg, cells, device, trainable=True)
    model = op.model
    grads = {k: np.zeros(vp.shape, dtype=np.float64) for k in adjoint_map}
    n_shots = len(case["shot_m"])
    names = list(adjoint_map.keys())
    for begin in range(0, n_shots, batch_size):
        ids = np.arange(begin, min(begin + batch_size, n_shots))
        p = op.forward(shot_index=ids, checkpoint_segments=ckpt)["p"]
        for idx, name in enumerate(names):
            adj_np = adjoint_map[name][ids]
            adj_t = torch.as_tensor(adj_np, device=device, dtype=p.dtype)
            model.vp.grad = None
            p[:, :adj_t.shape[1]].backward(adj_t, retain_graph=(idx + 1 < len(names)))
            grads[name] += model.vp.grad.detach().cpu().numpy()
        del p
    del op, model
    gc.collect()
    torch.cuda.empty_cache()
    for name, g in grads.items():
        if not np.isfinite(g).all():
            raise RuntimeError(f"物理 Vp 梯度含非有限值: {name} (cells={cells})")
    return grads


def run_cycle_skip_scan(case, high: int, dt: float, taper_np: np.ndarray, mask_np: np.ndarray,
                        support_nt: int, floor_specs, device: str) -> dict:
    """复用单道时移扫描逻辑，在近/中/远代表道扫描 ±1.5 周期，验证 WS-dUOT 抗周波跳跃能力。"""
    pulse = case[f"pulse_{high}"]
    obs = case[f"obs_{high}"]
    offsets = case["offset"]
    peak_hz = peak_frequency(pulse, dt)
    period = 1.0 / peak_hz
    half_period = 0.5 * period
    span_s = 1.5 * period
    step_s = 4.0 * dt
    n_steps = int(round(span_s / step_s))
    delays = np.arange(-n_steps, n_steps + 1, dtype=np.float64) * step_s

    # 抽取 4 条覆盖近/中/远的代表道：边炮 x=100 m 的 ~3/7/11 km 与中炮 x=8500 m 的 ~7 km
    picks = []
    for shot_idx, target_off in ((0, 3000.0), (0, 7000.0), (0, 11000.0), (2, 7000.0)):
        good_r = np.where(mask_np[shot_idx])[0]
        r_idx = int(good_r[np.argmin(np.abs(offsets[shot_idx, good_r] - target_off))])
        picks.append((shot_idx, r_idx, float(case["shot_m"][shot_idx]), float(offsets[shot_idx, r_idx])))

    l2_loss = Misfit_waveform_L2(dt=dt)
    trace_reports = {}
    for shot_idx, r_idx, sx, off_m in picks:
        label = f"s{int(sx)}_off{int(round(off_m))}"
        raw_trace = torch.tensor(obs[shot_idx, :support_nt, r_idx], dtype=torch.float64, device=device)
        taper_1d = torch.tensor(taper_np[shot_idx, :support_nt, r_idx], dtype=torch.float64, device=device)
        delay_t = torch.tensor(delays, dtype=torch.float64, device=device)[:, None]
        obs_w = (raw_trace * taper_1d).unsqueeze(0).expand(len(delays), -1)

        # 原生 L2 基线（确认扫描区间存在跳周局部极小值）
        with torch.no_grad():
            shifted_no_grad = shift_trace_dt(raw_trace, delay_t, dt) * taper_1d
            l2_vals = np.array([
                float(l2_loss.forward(shifted_no_grad[k:k+1, :, None], obs_w[k:k+1, :, None]))
                for k in range(len(delays))
            ])
        l2_min = (l2_vals[1:-1] <= l2_vals[:-2]) & (l2_vals[1:-1] <= l2_vals[2:])
        l2_min &= (l2_vals[1:-1] < l2_vals[:-2]) | (l2_vals[1:-1] < l2_vals[2:])

        h = dt / 4.0
        deriv = (shift_trace_dt(raw_trace, delay_t + h, dt) - shift_trace_dt(raw_trace, delay_t - h, dt)) / (2.0 * h)
        deriv_w = deriv * taper_1d
        interval = (np.abs(delays) >= half_period) & (np.abs(delays) <= span_s)

        per_cfg = dict(
            shot_m=sx,
            offset_m=off_m,
            peak_hz=peak_hz,
            half_period_ms=half_period * 1000.0,
            sweep_span_ms=span_s * 1000.0,
            l2_local_minima_ms=(delays[1:-1][l2_min] * 1000.0).tolist(),
            l2_has_cycle_skipping=bool(len(delays[1:-1][l2_min]) > 1),
            configs={},
        )

        for name, amp_floor, mass_floor in floor_specs:
            ws, _ = make_ws_duot(
                dt, support_nt, high,
                trace_mask=None,
                amplitude_floor=amp_floor,
                mass_floor=mass_floor,
                chunk_size=128,
                cache_observed=False,
            )
            syn_w = (shift_trace_dt(raw_trace, delay_t, dt) * taper_1d).detach().requires_grad_(True)
            losses = ws.trace_losses(syn_w[..., None], obs_w[..., None])[:, 0]
            losses.sum().backward()
            grad = syn_w.grad.detach()
            directional = (grad * deriv_w).sum(dim=1).cpu().numpy()
            grad_norm = grad.norm(dim=1).cpu().numpy()
            vals = losses.detach().cpu().numpy()
            finite = bool(np.isfinite(vals).all() and np.isfinite(grad_norm).all())
            nonzero = bool((grad_norm[delays != 0.0] > 0.0).all())
            meaningful = grad_norm >= 1e-4 * float(grad_norm[delays != 0.0].max())
            restoring = (delays * directional > 0.0) & meaningful
            restoring_frac = float(restoring[interval].mean()) if interval.any() else 0.0
            # 同时记录远于半周期区间的平均恢复斜率强度
            min_delay = float(delays[int(np.argmin(vals))])
            loc_min = (vals[1:-1] <= vals[:-2]) & (vals[1:-1] <= vals[2:])
            loc_min &= (vals[1:-1] < vals[:-2]) | (vals[1:-1] < vals[2:])
            loc_min_ms = (delays[1:-1][loc_min] * 1000.0).tolist()
            passed = bool(finite and nonzero and abs(min_delay) <= step_s and restoring_frac >= 0.90 and len(loc_min_ms) == 1)
            per_cfg["configs"][name] = dict(
                passed=passed,
                finite=finite,
                nonzero_gradient=nonzero,
                minimum_delay_ms=min_delay * 1000.0,
                local_minima_ms=loc_min_ms,
                restoring_fraction=restoring_frac,
                mean_abs_slope_gt_half_period=float(np.mean(np.abs(directional[interval]))),
                sinkhorn_iterations=ws.last_iterations,
                sinkhorn_residual_s2=ws.last_residual,
            )
        trace_reports[label] = per_cfg
        torch.cuda.empty_cache()

    summary_by_cfg = {}
    for name, _, _ in floor_specs:
        entries = [tr["configs"][name] for tr in trace_reports.values()]
        summary_by_cfg[name] = dict(
            all_traces_passed=all(e["passed"] for e in entries),
            min_restoring_fraction=min(e["restoring_fraction"] for e in entries),
            max_local_minima_count=max(len(e["local_minima_ms"]) for e in entries),
        )
    return dict(peak_hz=peak_hz, period_ms=period * 1000.0, summary_by_config=summary_by_cfg, traces=trace_reports)


def compute_bottom_jacobians(case, high: int, cfg: dict, ref_cells: int, device: str) -> dict:
    """在 25 m 起点模型上用中心差分计算三处底部 250 m 探测球的局部 J δVp（相对扰动 ±1%）。"""
    pulse = case[f"pulse_{high}"]
    xx, zz = np.meshgrid(case["x"], case["z"])
    vp = case["start"]
    jacobians = {}
    for name, (cx, cz) in BOTTOM_PROBES.items():
        dist = np.hypot(xx - cx, zz - cz)
        win = (0.5 * (1.0 + np.cos(np.pi * np.minimum(dist / PROBE_RADIUS_M, 1.0)))).astype(np.float32)
        direction = vp * win
        frac = 0.01
        plus = forward_pressure(case, vp + frac * direction, pulse, cfg, ref_cells, device)
        minus = forward_pressure(case, vp - frac * direction, pulse, cfg, ref_cells, device)
        jacobians[name] = ((plus - minus) / (2.0 * frac)).astype(np.float32)
        del plus, minus
    return jacobians


def evaluate_deep_sensitivity(jacobians: dict, adj_ref_map: dict, adj_cand_map: dict,
                              grad_ref_map: dict, bottom_mask: np.ndarray,
                              baseline_key: str = "decoupled_1e-6") -> dict:
    """评价各 floor 配置对三处底部扰动的方向导数保持率、48 格相对误差及深部梯度方向保持。"""
    base_dir = {}
    for probe, jac in jacobians.items():
        nt = adj_ref_map[baseline_key]["adjoint"].shape[1]
        base_dir[probe] = float(np.sum(adj_ref_map[baseline_key]["adjoint"].astype(np.float64) * jac[:, :nt].astype(np.float64)))
    base_bot = grad_ref_map[baseline_key][bottom_mask].astype(np.float64)
    base_bot_norm = float(np.linalg.norm(base_bot))

    report = {}
    for key in adj_ref_map:
        if key == "l2":
            continue
        nt = adj_ref_map[key]["adjoint"].shape[1]
        probes = {}
        for probe, jac in jacobians.items():
            j_sub = jac[:, :nt].astype(np.float64)
            d_ref = float(np.sum(adj_ref_map[key]["adjoint"].astype(np.float64) * j_sub))
            d_cand = float(np.sum(adj_cand_map[key]["adjoint"].astype(np.float64) * j_sub))
            rel_diff = abs(d_cand - d_ref) / max(abs(d_ref), 1e-30)
            retention = d_ref / base_dir[probe] if abs(base_dir[probe]) > 1e-30 else None
            probes[probe] = dict(
                directional_ref=d_ref,
                directional_48=d_cand,
                relative_diff_48_vs_ref=rel_diff,
                retention_vs_1e6=retention,
            )
        cur_bot = grad_ref_map[key][bottom_mask].astype(np.float64)
        cur_norm = float(np.linalg.norm(cur_bot))
        cos_vs_1e6 = float(np.dot(cur_bot, base_bot) / (cur_norm * base_bot_norm)) if cur_norm * base_bot_norm > 1e-30 else None
        report[key] = dict(
            bottom500_norm_ratio_vs_1e6=(cur_norm / base_bot_norm) if base_bot_norm > 1e-30 else None,
            bottom500_cosine_vs_1e6=cos_vs_1e6,
            probes=probes,
        )
    return report


def run_verification(high: int, device: str, out: Path, identity: dict):
    t_start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "run_status.json", dict(identity, state="running", phase="load_archive", high_hz=high))

    with np.load(ARCHIVE / "coarse_inputs.npz") as arc:
        case = {k: arc[k] for k in arc.files}
    with np.load(ARCHIVE / f"coarse/reference_{high}.npz") as arc:
        ref_pressures = {k: arc[k] for k in arc.files}
    ref_meta = json.loads((ARCHIVE / f"coarse/reference_{high}.json").read_text())

    dx = float(case["x"][1] - case["x"][0])
    dt = float(case["t"][1] - case["t"][0])
    t = case["t"]
    nt_10 = int(np.searchsorted(t, 10.0, side="right"))
    nt_12 = len(t)
    nz, nx = case["vp"].shape
    cfg = dict(
        nx=nx, nz=nz, dx_m=dx, dz_m=dx, dt_s=dt, acquisition_z=round(75.0 / dx),
        source_f0_hz=6.0, free_surface=False, abc_type="split_pml", vp_bound_m_s=[1000.0, 4800.0],
    )
    pulse = case[f"pulse_{high}"]
    obs = case[f"obs_{high}"]
    offsets = case["offset"]
    shot_m = case["shot_m"]
    gate_masks = gate_region_masks(case["x"], case["z"])
    ext_masks = extended_region_masks(case["x"], case["z"])

    # 两套时间窗：历史 12 s 窗（完全复用归档）与新统一 8.5->10.0 s 归零窗
    taper_orig = case[f"taper_{high}"]
    good_orig = case[f"use_{high}"]
    weight_orig = case[f"weight_{high}"]
    taper_10s, good_10s, weight_10s = build_stage_window(t, offsets, shot_m, obs, taper_mode="10s_8p5", max_offset_m=12000.0)

    # ---------- Phase 0: 厚参考收口（5 Hz 补 288 格）+ 缓存 48 格压力 + 弱子窗保护复核 ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase0_ref_and_waveform", high_hz=high))
    ref_truth_cells = int(ref_meta["truth"]["cells"])
    ref_start_cells = int(ref_meta["start"]["cells"])
    ref_truth_p = ref_pressures["truth"]
    ref_start_p = ref_pressures["start"]

    extra_ref_report = {}
    if high == 5 and not ref_meta["start"]["passed"]:
        print("[Phase 0] 5 Hz 起点厚参考在 160->224 未收敛，补充 288 格核查...", flush=True)
        p_start_288 = forward_pressure(case, case["start"], pulse, cfg, 288, device)
        save_npz(out / "reference_5_start_288.npz", start=p_start_288)
        extra_ref_report["orig_12s_224_vs_288"] = wave_qc_with_weak_guard(
            t, offsets, shot_m, good_orig, taper_orig, ref_start_p, p_start_288, 0.0025
        )
        extra_ref_report["taper_10s_224_vs_288"] = wave_qc_with_weak_guard(
            t, offsets, shot_m, good_10s, taper_10s, ref_start_p, p_start_288, 0.0025
        )
        ref_start_p = p_start_288
        ref_start_cells = 288
        print(
            f"[Phase 0] 5 Hz 224->288: orig_guarded={extra_ref_report['orig_12s_224_vs_288']['passed_guarded']['lt12']}, "
            f"orig_raw={extra_ref_report['orig_12s_224_vs_288']['passed_raw']['lt12']}, "
            f"10s_guarded={extra_ref_report['taper_10s_224_vs_288']['passed_guarded']['lt12']}",
            flush=True,
        )

    print(f"[Phase 0] 正演缓存 {high} Hz 48 格真值与起点压力...", flush=True)
    cand_48_truth = forward_pressure(case, case["vp"], pulse, cfg, CANDIDATE_CELLS, device)
    cand_48_start = forward_pressure(case, case["start"], pulse, cfg, CANDIDATE_CELLS, device)
    save_npz(out / f"cand_48_{high}hz.npz", truth=cand_48_truth, start=cand_48_start)

    phase0 = dict(
        ref_truth_cells=ref_truth_cells,
        ref_start_cells=ref_start_cells,
        ref_archive_passed=dict(truth=ref_meta["truth"]["passed"], start=ref_meta["start"]["passed"]),
        extra_start_288_check=extra_ref_report,
        waveform_48_orig_12s=dict(
            truth=wave_qc_with_weak_guard(t, offsets, shot_m, good_orig, taper_orig, cand_48_truth, ref_truth_p, 0.01),
            start=wave_qc_with_weak_guard(t, offsets, shot_m, good_orig, taper_orig, cand_48_start, ref_start_p, 0.01),
        ),
        waveform_48_taper_10s=dict(
            truth=wave_qc_with_weak_guard(t, offsets, shot_m, good_10s, taper_10s, cand_48_truth, ref_truth_p, 0.01),
            start=wave_qc_with_weak_guard(t, offsets, shot_m, good_10s, taper_10s, cand_48_start, ref_start_p, 0.01),
        ),
        good_trace_counts=dict(
            orig_lt12=int(good_orig.sum()),
            taper10s_lt12=int(good_10s.sum()),
            orig_lt10=int((good_orig & (offsets < 10000.0)).sum()),
            taper10s_lt10=int((good_10s & (offsets < 10000.0)).sum()),
        ),
    )
    save_json(out / "phase0_waveform_and_ref.json", phase0)

    # ---------- Phase 1: 原时间窗不变，独立验证 amplitude_floor（解耦 + 耦合对照） ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase1_floor_orig_window", high_hz=high))
    print(f"[Phase 1] {high} Hz 原 12 s 时间窗下独立扫描 amplitude_floor...", flush=True)
    # 10 s 截断下统一支撑域 support_nt=nt_12，同时记录历史未补零 nt_10 的伴随源差以作对照
    adj_ref_orig_10 = compute_adjoints_on_pressures(
        ref_start_p, obs, taper_orig, good_orig, weight_orig, dt, high, nt_10, nt_12, FLOOR_CONFIGS, device
    )
    adj_48_orig_10 = compute_adjoints_on_pressures(
        cand_48_start, obs, taper_orig, good_orig, weight_orig, dt, high, nt_10, nt_12, FLOOR_CONFIGS, device
    )
    adj_48_orig_12 = compute_adjoints_on_pressures(
        cand_48_start, obs, taper_orig, good_orig, weight_orig, dt, high, nt_12, nt_12, FLOOR_CONFIGS, device
    )

    adjoint_diffs_orig = {
        key: adjoint_diff_stats(adj_48_orig_10[key]["adjoint"], adj_ref_orig_10[key]["adjoint"], t, offsets, good_orig)
        for key in adj_ref_orig_10
    }
    # 反传物理 Vp 梯度（单次正演共享反传 L2 + 5 组 floor）
    print(f"[Phase 1] 反传 {high} Hz 厚参考 ({ref_start_cells} 格) 10 s 物理梯度...", flush=True)
    grad_ref_orig_10 = backprop_adjoints(
        case, case["start"], pulse, cfg, ref_start_cells,
        {k: v["adjoint"] for k, v in adj_ref_orig_10.items()}, device,
    )
    print(f"[Phase 1] 反传 {high} Hz 候选 (48 格) 10 s 与 12 s 物理梯度...", flush=True)
    grad_48_orig_10 = backprop_adjoints(
        case, case["start"], pulse, cfg, CANDIDATE_CELLS,
        {k: v["adjoint"] for k, v in adj_48_orig_10.items()}, device,
    )
    grad_48_orig_12 = backprop_adjoints(
        case, case["start"], pulse, cfg, CANDIDATE_CELLS,
        {k: v["adjoint"] for k, v in adj_48_orig_12.items()}, device,
    )

    grad_tests_orig = {}
    for key in adj_ref_orig_10:
        b_metrics = gradient_metrics(grad_48_orig_10[key], grad_ref_orig_10[key], gate_masks)
        d_metrics = gradient_metrics(grad_48_orig_10[key], grad_48_orig_12[key], gate_masks)
        grad_tests_orig[key] = dict(
            loss_ref_10s=adj_ref_orig_10[key]["loss"],
            loss_48_10s=adj_48_orig_10[key]["loss"],
            loss_48_12s=adj_48_orig_12[key]["loss"],
            sinkhorn_48_10s=adj_48_orig_10[key]["sinkhorn"],
            boundary_48_vs_ref_10s=b_metrics,
            boundary_passed=all(r["passed"] for r in b_metrics.values()),
            duration_10s_vs_12s_unified_support=d_metrics,
            duration_passed=all(r["passed"] for r in d_metrics.values()),
        )

    phase1 = dict(
        window="orig_12s",
        support_nt=nt_12,
        ref_start_cells=ref_start_cells,
        candidate_cells=CANDIDATE_CELLS,
        adjoint_diff_48_vs_ref_10s=adjoint_diffs_orig,
        gradient_tests=grad_tests_orig,
    )
    save_json(out / "phase1_floor_orig_window.json", phase1)
    save_npz(
        out / "phase1_gradients_orig.npz",
        **{f"ref10_{k}": v for k, v in grad_ref_orig_10.items()},
        **{f"c48_10_{k}": v for k, v in grad_48_orig_10.items()},
        **{f"c48_12_{k}": v for k, v in grad_48_orig_12.items()},
    )
    for key, val in grad_tests_orig.items():
        bm = val["boundary_48_vs_ref_10s"]
        print(
            f"[Phase 1][{key:14s}] adj_rel={adjoint_diffs_orig[key]['all']['relative_l2']*100:.2f}% | "
            f"grad full={bm['full']['relative_l2']*100:.2f}% bot={bm['bottom500']['relative_l2']*100:.2f}% "
            f"L={bm['left100']['relative_l2']*100:.2f}% R={bm['right100']['relative_l2']*100:.2f}% "
            f"pass={val['boundary_passed']}",
            flush=True,
        )

    # ---------- Phase 2: 深部扰动灵敏度 + 单道时移扫描 + 选择最小 floor ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase2_sensitivity_and_cycle_skip", high_hz=high))
    print(f"[Phase 2] 计算 {high} Hz 三处底部探测球中心差分 J δVp (cells={ref_start_cells})...", flush=True)
    bottom_jacs = compute_bottom_jacobians(case, high, cfg, ref_start_cells, device)
    deep_sens_orig = evaluate_deep_sensitivity(
        bottom_jacs, adj_ref_orig_10, adj_48_orig_10, grad_ref_orig_10, gate_masks["bottom500"]
    )
    print(f"[Phase 2] 执行 {high} Hz 单道时移扫描 (±1.5 T)...", flush=True)
    cycle_skip_orig = run_cycle_skip_scan(case, high, dt, taper_orig, good_orig, nt_12, FLOOR_CONFIGS, device)

    # 按协议选出满足要求的最小 floor（在解耦系列 1e-6 -> 1e-3 -> 3e-3 中依次挑选）
    ordered_decoupled = ("decoupled_1e-6", "decoupled_1e-3", "decoupled_3e-3")
    selected_key = None
    selection_trace = {}
    for key in ordered_decoupled:
        b_ok = grad_tests_orig[key]["boundary_passed"]
        cs_ok = cycle_skip_orig["summary_by_config"][key]["all_traces_passed"]
        bot_cos = deep_sens_orig[key]["bottom500_cosine_vs_1e6"]
        bot_norm_ratio = deep_sens_orig[key]["bottom500_norm_ratio_vs_1e6"]
        probe_rets = [abs(p["retention_vs_1e6"]) for p in deep_sens_orig[key]["probes"].values() if p["retention_vs_1e6"] is not None]
        min_probe_ret = min(probe_rets) if probe_rets else 0.0
        sens_ok = bool(bot_cos is not None and bot_cos >= 0.90 and bot_norm_ratio is not None and bot_norm_ratio >= 0.30 and min_probe_ret >= 0.30)
        selection_trace[key] = dict(
            boundary_passed_orig_window=b_ok,
            cycle_skip_passed=cs_ok,
            deep_sensitivity_ok=sens_ok,
            bottom500_cosine_vs_1e6=bot_cos,
            bottom500_norm_ratio_vs_1e6=bot_norm_ratio,
            min_probe_retention=min_probe_ret,
        )
        if selected_key is None and b_ok and cs_ok and sens_ok:
            selected_key = key

    if selected_key is None:
        # 若原时间窗下边界梯度仍未全部过线，优先在通过抗跳周与深部保持的最小解耦 floor 中挑边界误差最小者进入 Phase 3
        feasible = [k for k in ordered_decoupled if selection_trace[k]["cycle_skip_passed"] and selection_trace[k]["deep_sensitivity_ok"]]
        pool = feasible if feasible else list(ordered_decoupled[1:])
        selected_key = min(
            pool,
            key=lambda k: max(r["relative_l2"] for r in grad_tests_orig[k]["boundary_48_vs_ref_10s"].values()),
        )

    selected_amp_floor = dict((n, af) for n, af, _ in FLOOR_CONFIGS)[selected_key]
    phase2 = dict(
        deep_sensitivity_orig_window=deep_sens_orig,
        cycle_skip_orig_window=cycle_skip_orig,
        selection_trace=selection_trace,
        selected_floor_key=selected_key,
        selected_amplitude_floor=selected_amp_floor,
        selected_mass_floor=1e-6,
    )
    save_json(out / "phase2_sensitivity_and_cycle_skip.json", phase2)
    print(f"[Phase 2] {high} Hz 选定最小候选 floor: {selected_key} (amplitude_floor={selected_amp_floor}, mass_floor=1e-6)", flush=True)

    # ---------- Phase 3: 独立验证 8.5->10.0 s 归零时间窗与统一支撑域 ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase3_window_10s", high_hz=high))
    print(f"[Phase 3] {high} Hz 独立验证 8.5->10.0 s 平滑归零时间窗（含全部 3 档解耦 floor 对照）...", flush=True)
    phase3_specs = tuple(spec for spec in FLOOR_CONFIGS if spec[0].startswith("decoupled_"))
    adj_ref_10s_10 = compute_adjoints_on_pressures(
        ref_start_p, obs, taper_10s, good_10s, weight_10s, dt, high, nt_10, nt_12, phase3_specs, device
    )
    adj_ref_10s_12 = compute_adjoints_on_pressures(
        ref_start_p, obs, taper_10s, good_10s, weight_10s, dt, high, nt_12, nt_12, phase3_specs, device
    )
    adj_48_10s_10 = compute_adjoints_on_pressures(
        cand_48_start, obs, taper_10s, good_10s, weight_10s, dt, high, nt_10, nt_12, phase3_specs, device
    )
    adj_48_10s_12 = compute_adjoints_on_pressures(
        cand_48_start, obs, taper_10s, good_10s, weight_10s, dt, high, nt_12, nt_12, phase3_specs, device
    )
    # 厚参考 12 s 原窗梯度，用于严格区分“不同有效时间窗的物理信息差异”
    adj_ref_orig_12 = compute_adjoints_on_pressures(
        ref_start_p, obs, taper_orig, good_orig, weight_orig, dt, high, nt_12, nt_12, phase3_specs, device
    )

    grad_ref_10s_10 = backprop_adjoints(
        case, case["start"], pulse, cfg, ref_start_cells,
        {k: v["adjoint"] for k, v in adj_ref_10s_10.items()}, device,
    )
    grad_ref_orig_12 = backprop_adjoints(
        case, case["start"], pulse, cfg, ref_start_cells,
        {k: v["adjoint"] for k, v in adj_ref_orig_12.items()}, device,
    )
    grad_48_10s_10 = backprop_adjoints(
        case, case["start"], pulse, cfg, CANDIDATE_CELLS,
        {k: v["adjoint"] for k, v in adj_48_10s_10.items()}, device,
    )
    grad_48_10s_12 = backprop_adjoints(
        case, case["start"], pulse, cfg, CANDIDATE_CELLS,
        {k: v["adjoint"] for k, v in adj_48_10s_12.items()}, device,
    )

    # 8.5->10.0 s 窗下的深部扰动灵敏度 + 抗跳周复核
    deep_sens_10s = evaluate_deep_sensitivity(
        bottom_jacs, adj_ref_10s_10, adj_48_10s_10, grad_ref_10s_10, gate_masks["bottom500"]
    )
    cycle_skip_10s = run_cycle_skip_scan(case, high, dt, taper_10s, good_10s, nt_12, phase3_specs, device)

    window_tests = {}
    for key in adj_ref_10s_10:
        b_fixed = gradient_metrics(grad_48_10s_10[key], grad_ref_10s_10[key], gate_masks)
        d_fixed = gradient_metrics(grad_48_10s_10[key], grad_48_10s_12[key], gate_masks)
        # 物理信息差异：同一厚参考 12 s 波场上，8.5->10.0 s 有效窗 vs 原 12 s 有效窗
        phys_diff = gradient_metrics(grad_ref_10s_10[key], grad_ref_orig_12[key], gate_masks)
        # 深部三探测球在 8.5->10.0 s vs 原 12 s 窗下的方向导数保留率
        probe_window_ret = {}
        for probe, jac in bottom_jacs.items():
            d_10 = float(np.sum(adj_ref_10s_10[key]["adjoint"].astype(np.float64) * jac[:, :nt_10].astype(np.float64)))
            d_12 = float(np.sum(adj_ref_orig_12[key]["adjoint"].astype(np.float64) * jac[:, :nt_12].astype(np.float64)))
            probe_window_ret[probe] = dict(
                directional_10s_window=d_10,
                directional_orig_12s_window=d_12,
                retention_10s_vs_12s=(d_10 / d_12) if abs(d_12) > 1e-30 else None,
            )
        window_tests[key] = dict(
            adjoint_diff_48_vs_ref_10s=adjoint_diff_stats(
                adj_48_10s_10[key]["adjoint"], adj_ref_10s_10[key]["adjoint"], t, offsets, good_10s
            ),
            fixed_objective_boundary_48_vs_ref=b_fixed,
            fixed_objective_boundary_passed=all(r["passed"] for r in b_fixed.values()),
            fixed_objective_duration_10s_vs_12s=d_fixed,
            fixed_objective_duration_passed=all(r["passed"] for r in d_fixed.values()),
            physical_window_difference_10s_vs_orig12s_on_thick_ref=phys_diff,
            physical_deep_probe_retention_10s_vs_orig12s=probe_window_ret,
        )

    # 在 8.5->10.0 s 窗下再次按“满足要求的最小 floor”确认最终正式验收配置
    final_key = None
    for key in ordered_decoupled:
        ok_b = window_tests[key]["fixed_objective_boundary_passed"]
        ok_d = window_tests[key]["fixed_objective_duration_passed"]
        ok_cs = cycle_skip_10s["summary_by_config"][key]["all_traces_passed"]
        bot_cos = deep_sens_10s[key]["bottom500_cosine_vs_1e6"]
        ok_s = bool(bot_cos is not None and bot_cos >= 0.90)
        if final_key is None and ok_b and ok_d and ok_cs and ok_s:
            final_key = key
    if final_key is None:
        final_key = selected_key
    final_amp_floor = dict((n, af) for n, af, _ in FLOOR_CONFIGS)[final_key]

    phase3 = dict(
        window="10s_8p5",
        support_nt=nt_12,
        deep_sensitivity_10s_window=deep_sens_10s,
        cycle_skip_10s_window=cycle_skip_10s,
        window_tests=window_tests,
        final_selected_floor_key=final_key,
        final_selected_amplitude_floor=final_amp_floor,
        final_selected_mass_floor=1e-6,
    )
    save_json(out / "phase3_window_and_duration.json", phase3)
    save_npz(
        out / "phase3_gradients_10s.npz",
        **{f"ref10_{k}": v for k, v in grad_ref_10s_10.items()},
        **{f"reforig12_{k}": v for k, v in grad_ref_orig_12.items()},
        **{f"c48_10_{k}": v for k, v in grad_48_10s_10.items()},
        **{f"c48_12_{k}": v for k, v in grad_48_10s_12.items()},
    )
    for key, val in window_tests.items():
        bm = val["fixed_objective_boundary_48_vs_ref"]
        dm = val["fixed_objective_duration_10s_vs_12s"]
        print(
            f"[Phase 3][{key:14s}] bnd(full={bm['full']['relative_l2']*100:.2f}%, bot={bm['bottom500']['relative_l2']*100:.2f}%, "
            f"L={bm['left100']['relative_l2']*100:.2f}%, R={bm['right100']['relative_l2']*100:.2f}%, pass={val['fixed_objective_boundary_passed']}) | "
            f"dur_fixed(max={max(r['relative_l2'] for r in dm.values())*100:.3f}%, pass={val['fixed_objective_duration_passed']})",
            flush=True,
        )

    # ---------- Phase 4: 25 m 粗化真值相对 12.5 m 观测的跨网格残余梯度 ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase4_cross_grid_residual", high_hz=high))
    print(f"[Phase 4] 检查 {high} Hz 25 m 粗化真值相对 12.5 m 观测的残余梯度 ({final_key})...", flush=True)
    final_spec = ((final_key, final_amp_floor, 1e-6),)
    adj_cross = compute_adjoints_on_pressures(
        cand_48_truth, obs, taper_10s, good_10s, weight_10s, dt, high, nt_10, nt_12, final_spec, device
    )
    grad_cross = backprop_adjoints(
        case, case["vp"], pulse, cfg, CANDIDATE_CELLS,
        {k: v["adjoint"] for k, v in adj_cross.items()}, device,
    )
    cross_report = {}
    for key in ("l2", final_key):
        g_c = grad_cross[key]
        g_s = grad_48_10s_10[key]
        regions = {}
        for rname, rmask in ext_masks.items():
            a = g_c[rmask].astype(np.float64)
            b = g_s[rmask].astype(np.float64)
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            cos = float(np.dot(a, b) / (na * nb)) if na * nb > 1e-30 else None
            proj = float(np.dot(a, b) / (nb * nb)) if nb > 1e-30 else None
            regions[rname] = dict(
                norm_cross=na,
                norm_start=nb,
                norm_ratio_cross_over_start=(na / nb) if nb > 1e-30 else None,
                cosine_with_start_grad=cos,
                signed_projection_on_start=proj,
            )
        cross_report[key] = dict(
            cross_loss=adj_cross[key]["loss"],
            start_loss=adj_48_10s_10[key]["loss"],
            loss_ratio_cross_over_start=adj_cross[key]["loss"] / max(adj_48_10s_10[key]["loss"], 1e-30),
            regions=regions,
        )
    save_json(out / "phase4_cross_grid_residual.json", dict(
        window="10s_8p5", candidate_cells=CANDIDATE_CELLS, selected_floor_key=final_key, results=cross_report
    ))
    save_npz(out / "phase4_cross_grid_gradients.npz", **{f"cross_{k}": v for k, v in grad_cross.items()})

    # ---------- Phase 5: 选定配置的 25 m 正式验收汇总 ----------
    save_json(out / "run_status.json", dict(identity, state="running", phase="phase5_summary", high_hz=high))
    if high == 5 and extra_ref_report:
        thick_ref_ok = bool(ref_meta["truth"]["passed"] and extra_ref_report["taper_10s_224_vs_288"]["passed_guarded"]["lt12"])
    else:
        thick_ref_ok = bool(ref_meta["truth"]["passed"] and ref_meta["start"]["passed"])

    wf_10s_truth_ok = bool(phase0["waveform_48_taper_10s"]["truth"]["passed_guarded"]["lt12"])
    wf_10s_start_ok = bool(phase0["waveform_48_taper_10s"]["start"]["passed_guarded"]["lt12"])
    wf_ok = wf_10s_truth_ok and wf_10s_start_ok

    l2_bnd_ok = window_tests["l2"]["fixed_objective_boundary_passed"]
    l2_dur_ok = window_tests["l2"]["fixed_objective_duration_passed"]
    ws_bnd_ok = window_tests[final_key]["fixed_objective_boundary_passed"]
    ws_dur_ok = window_tests[final_key]["fixed_objective_duration_passed"]
    cs_ok = cycle_skip_10s["summary_by_config"][final_key]["all_traces_passed"]
    formal_passed = bool(thick_ref_ok and wf_ok and l2_bnd_ok and l2_dur_ok and ws_bnd_ok and ws_dur_ok and cs_ok)

    provenance_files = [
        ARCHIVE / "coarse_inputs.npz",
        REPO / "ADFWI/fwi/misfit/ws_duot.py",
        SCRIPT_DIR / "marmousi_working_window_common.py",
        Path(__file__).resolve(),
    ]
    summary = dict(
        high_hz=high,
        grid="25 m (681x121)",
        candidate_cells=CANDIDATE_CELLS,
        ref_truth_cells=ref_truth_cells,
        ref_start_cells=ref_start_cells,
        selected_config=dict(
            key=final_key,
            amplitude_floor=final_amp_floor,
            mass_floor=1e-6,
            taper="10s_8p5 (8.5->10.0 s cosine to zero, unified across offsets)",
            support_nt=nt_12,
            record_s=10.0,
            max_offset_m=12000.0,
        ),
        gates=dict(
            thick_reference_passed=thick_ref_ok,
            waveform_48_guarded_passed=wf_ok,
            waveform_48_raw_passed=bool(
                phase0["waveform_48_taper_10s"]["truth"]["passed_raw"]["lt12"]
                and phase0["waveform_48_taper_10s"]["start"]["passed_raw"]["lt12"]
            ),
            l2_gradient_boundary_passed=l2_bnd_ok,
            l2_gradient_duration_fixed_passed=l2_dur_ok,
            ws_duot_gradient_boundary_passed=ws_bnd_ok,
            ws_duot_gradient_duration_fixed_passed=ws_dur_ok,
            cycle_skipping_10s_passed=cs_ok,
            formal_25m_passed=formal_passed,
        ),
        key_numbers=dict(
            ws_boundary_10s=window_tests[final_key]["fixed_objective_boundary_48_vs_ref"],
            ws_duration_fixed_10s_vs_12s=window_tests[final_key]["fixed_objective_duration_10s_vs_12s"],
            ws_physical_window_diff_10s_vs_orig12s=window_tests[final_key]["physical_window_difference_10s_vs_orig12s_on_thick_ref"],
            cross_grid_residual_ws_bottom500=cross_report[final_key]["regions"]["bottom500"],
            cross_grid_residual_l2_bottom500=cross_report["l2"]["regions"]["bottom500"],
        ),
        elapsed_s=time.monotonic() - t_start,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        file_sha256={str(p): sha256(p) for p in provenance_files},
    )
    save_json(out / "summary.json", summary)
    save_json(out / "run_status.json", dict(
        identity, state="completed", phase="done", high_hz=high,
        formal_25m_passed=formal_passed, selected_floor_key=final_key, elapsed_s=summary["elapsed_s"],
    ))
    print(f"[DONE] {high} Hz 验证完成 ({summary['elapsed_s']:.1f} s) | selected={final_key} | formal_25m_passed={formal_passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high", type=int, choices=(3, 5), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"请选择独立新输出目录，避免覆盖历史结果: {out}")

    identity = dict(
        pid=os.getpid(),
        host=os.uname().nodename,
        device=args.device,
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        gpu_name=torch.cuda.get_device_name(args.device) if torch.cuda.is_available() else "cpu",
    )
    try:
        run_verification(args.high, args.device, out, identity)
    except Exception:
        save_json(out / "run_status.json", dict(identity, state="failed", high_hz=args.high, error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
