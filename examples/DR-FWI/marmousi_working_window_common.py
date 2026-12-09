"""全宽 Marmousi-2 共享数据窗、WS-dUOT 构造、弱子窗判据与梯度度量。

供验证脚本、25 m 正式验收与后续低频反演入口共同导入，确保数据处理与目标函数口径严格一致。
"""

import numpy as np
import torch
import torch.nn.functional as F

from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT


# Step 2 冻结的三处底部 250 m 探测球心 (x_m, original_z_m)
BOTTOM_PROBES = dict(
    left_bottom=(2500.0, 3250.0),
    center_bottom=(8500.0, 3250.0),
    right_bottom=(14500.0, 3250.0),
)
PROBE_RADIUS_M = 250.0


def rms_fp64(value) -> float:
    """以 FP64 计算数组 RMS，保持输入量纲。"""
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def rel_l2_fp64(candidate, reference) -> float:
    """以 FP64 计算归一化 L2 差。"""
    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    denom = float(np.linalg.norm(b.ravel()))
    if denom <= 1e-30:
        return float("nan")
    return float(np.linalg.norm((a - b).ravel()) / denom)


def make_taper_original(t: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """历史 12 s 余弦窗：>=8 km 从 8 s 起衰减，其余从 9 s 起衰减，12 s 归零。"""
    begin = np.where(offsets >= 8000.0, 8.0, 9.0)
    frac = np.clip((t[None, :, None] - begin[:, None, :]) / (12.0 - begin[:, None, :]), 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * frac))).astype(np.float32)


def make_taper_10s(t: np.ndarray, offsets: np.ndarray, *, begin_s: float = 8.5, end_s: float = 10.0) -> np.ndarray:
    """统一 10 s 平滑归零余弦窗：全偏移在 begin_s -> end_s 平滑衰减，t >= end_s 严格为 0。"""
    if not (0.0 < begin_s < end_s):
        raise ValueError(f"无效窗参数: begin_s={begin_s}, end_s={end_s}")
    frac = np.clip((t - begin_s) / (end_s - begin_s), 0.0, 1.0)
    curve = (0.5 * (1.0 + np.cos(np.pi * frac))).astype(np.float32)
    curve[t >= end_s] = 0.0
    return np.broadcast_to(curve[None, :, None], (offsets.shape[0], len(t), offsets.shape[1])).copy()


def build_stage_window(t: np.ndarray, offsets: np.ndarray, shot_m: np.ndarray, observed: np.ndarray,
                       *, taper_mode: str = "10s_8p5", max_offset_m: float = 12000.0):
    """构建冻结阶段数据窗：返回 (taper, good_mask, post_loss_weights)。"""
    if taper_mode == "orig_12s":
        taper = make_taper_original(t, offsets)
    elif taper_mode == "10s_8p5":
        taper = make_taper_10s(t, offsets, begin_s=8.5, end_s=10.0)
    else:
        raise ValueError(f"未知 taper_mode: {taper_mode}")

    nt10 = int(np.searchsorted(t, 10.0, side="right"))
    peak = np.max(np.abs(observed[:, :nt10] * taper[:, :nt10]), axis=1)
    eligible = offsets < max_offset_m
    floors = 0.01 * np.array([np.median(p[m]) for p, m in zip(peak, eligible)])
    good = eligible & (peak > floors[:, None])
    edge_weight = np.where((shot_m < 400.0) | (shot_m > 16600.0), 0.5, 1.0).astype(np.float32)
    weights = np.broadcast_to(edge_weight[:, None], offsets.shape).copy()
    return taper, good, weights


def ws_duot_params(dt: float, support_nt: int, high_hz: float) -> dict:
    """按统一支撑长度与频带上限标定 WS-dUOT 时间与频率参数。"""
    spectrum_hz = (max(1.5, high_hz * 0.55), high_hz * 0.8, float(high_hz))
    return Misfit_WS_dUOT.calibrate_time_params(dt, support_nt, spectrum_hz)


def make_ws_duot(dt: float, support_nt: int, high_hz: float, *, trace_mask,
                 amplitude_floor: float, mass_floor=1e-6, max_iter: int = 512,
                 tolerance: float = 1e-5, chunk_size: int = 128, cache_observed: bool = False):
    """构造共享口径的 Misfit_WS_dUOT 实例。"""
    params = ws_duot_params(dt, support_nt, high_hz)
    ws = Misfit_WS_dUOT(
        dt,
        **params,
        amplitude_floor=amplitude_floor,
        mass_floor=mass_floor,
        max_iter=max_iter,
        tolerance=tolerance,
        chunk_size=chunk_size,
        trace_mask=trace_mask,
        pre_trace_normalize=True,
        trace_normalize=False,
        cache_observed=cache_observed,
    )
    return ws, dict(params, amplitude_floor=float(amplitude_floor),
                    mass_floor=None if mass_floor is None else float(mass_floor))


def align_time_support(tensor: torch.Tensor, support_nt: int) -> torch.Tensor:
    """右端零填充时间维至统一支撑长度，保证不同记录时长下 nfft、卷积长度与分箱一致。"""
    nt = tensor.shape[1]
    if nt == support_nt:
        return tensor
    if nt > support_nt:
        return tensor[:, :support_nt]
    return F.pad(tensor, (0, 0, 0, support_nt - nt))


def compute_loss_vectors(syn: torch.Tensor, obs: torch.Tensor, taper: torch.Tensor,
                         mask: torch.Tensor, dt: float, ws: Misfit_WS_dUOT,
                         *, support_nt: int = None):
    """返回 [炮, 道] 的 L2 与 WS-dUOT 逐道损失；后置整道权重由调用方在返回后施加。"""
    syn_w = syn * taper
    obs_w = obs * taper
    energy = (syn_w - obs_w).square().sum(dim=1) * dt
    active = mask & (energy > 0.0)
    l2 = torch.where(active, torch.where(active, energy, 1.0).sqrt(), 0.0)
    if support_nt is not None:
        syn_ws = align_time_support(syn_w, support_nt)
        obs_ws = align_time_support(obs_w, support_nt)
    else:
        syn_ws, obs_ws = syn_w, obs_w
    ws_vec = ws.trace_losses(syn_ws, obs_ws)
    return l2, ws_vec


def wave_qc_with_weak_guard(t: np.ndarray, offsets: np.ndarray, shot_m: np.ndarray,
                            good_mask: np.ndarray, taper: np.ndarray,
                            candidate: np.ndarray, reference: np.ndarray,
                            threshold: float, *, weak_rms_ratio: float = 0.01) -> dict:
    """按炮和有效偏移/时间窗评价波形差，恢复基于同偏移组 0–10 s RMS 的弱子窗判据并保留全部原始误差。"""
    a = candidate * taper
    b = reference * taper
    t_0_10 = (t >= 0.0) & (t < 10.0)
    windows = (
        ("lt10", 0.0, 10000.0, 0.0, 10.0, False),
        ("lt12", 0.0, 12000.0, 0.0, 10.0, False),
        ("10_12km", 10000.0, 12000.0, 0.0, 10.0, False),
        ("8_12km_8_10s", 8000.0, 12000.0, 8.0, 10.0, True),
        ("lt12_10_12s", 0.0, 12000.0, 10.0, 12.0, True),
    )
    rows = []
    for i, shot in enumerate(shot_m):
        for name, lo, hi, start, stop, allow_weak in windows:
            mask = good_mask[i] & (offsets[i] >= lo) & (offsets[i] < hi)
            if not mask.any():
                continue
            sample = (t >= start) & (t < stop)
            ref = b[i][np.ix_(sample, mask)]
            diff = a[i][np.ix_(sample, mask)] - ref
            whole = b[i][np.ix_(t_0_10, mask)]
            ref_l2 = float(np.linalg.norm(ref.astype(np.float64)))
            diff_l2 = float(np.linalg.norm(diff.astype(np.float64)))
            whole_l2 = float(np.linalg.norm(whole.astype(np.float64)))
            ref_rms = rms_fp64(ref)
            diff_rms = rms_fp64(diff)
            whole_rms = rms_fp64(whole)
            rel_l2 = diff_l2 / ref_l2 if ref_l2 > 1e-20 else None
            rel_rms = diff_rms / ref_rms if ref_rms > 1e-20 else None
            energy_frac = (ref_l2 / whole_l2) ** 2 if whole_l2 > 1e-20 else 0.0
            weak = bool(ref_rms < max(weak_rms_ratio * whole_rms, 1e-20))
            passed_raw = rel_l2 is not None and rel_l2 < threshold
            if allow_weak and weak:
                passed_guarded = None
            else:
                passed_guarded = (not weak) and passed_raw
            rows.append(dict(
                shot_m=float(shot),
                window=name,
                traces=int(mask.sum()),
                reference_l2=ref_l2,
                residual_l2=diff_l2,
                relative_l2=rel_l2,
                reference_rms=ref_rms,
                residual_rms=diff_rms,
                relative_rms=rel_rms,
                group_0_10s_rms=whole_rms,
                energy_fraction_of_group=energy_frac,
                weak_reference=weak,
                passed_raw=passed_raw,
                passed_guarded=passed_guarded,
            ))

    def agg(win_names, key):
        vals = [r[key] for r in rows if r["window"] in win_names and r[key] is not None]
        return all(vals) if vals else True

    scope_map = {
        "lt10": ("lt10",),
        "lt12": ("lt12", "10_12km", "8_12km_8_10s"),
    }
    return dict(
        threshold=threshold,
        weak_rms_ratio=weak_rms_ratio,
        weak_criterion="subwindow RMS < weak_rms_ratio * same-shot same-offset-group 0-10 s RMS (matches verify_marmousi_cpml.py)",
        passed_guarded={k: agg(v, "passed_guarded") for k, v in scope_map.items()},
        passed_raw={k: agg(v, "passed_raw") for k, v in scope_map.items()},
        rows=rows,
    )


def gate_region_masks(x: np.ndarray, z: np.ndarray) -> dict:
    """原有梯度验收四区域掩码（保持与历史验收一致）。"""
    xx, zz = np.meshgrid(x, z)
    return dict(
        full=np.ones(xx.shape, dtype=bool),
        bottom500=zz >= 3000.0,
        left100=xx < 100.0,
        right100=xx > x.max() - 100.0,
    )


def extended_region_masks(x: np.ndarray, z: np.ndarray) -> dict:
    """扩展区域掩码，用于跨网格残余梯度分层诊断。"""
    xx, zz = np.meshgrid(x, z)
    return dict(
        full=np.ones(xx.shape, dtype=bool),
        shallow_lt1500=zz < 1500.0,
        mid_1500_3000=(zz >= 1500.0) & (zz < 3000.0),
        bottom500=zz >= 3000.0,
        left100=xx < 100.0,
        right100=xx > x.max() - 100.0,
    )


def gradient_metrics(value: np.ndarray, reference: np.ndarray, masks: dict,
                     *, min_cosine: float = 0.99, max_rel_l2: float = 0.05) -> dict:
    """保持原有梯度验收口径：余弦 >= 0.99 且相对 L2 差 <= 5%。"""
    records = {}
    for name, mask in masks.items():
        a = np.asarray(value[mask], dtype=np.float64)
        b = np.asarray(reference[mask], dtype=np.float64)
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        product = norm_a * norm_b
        cosine = float(np.dot(a, b) / product) if product > 1e-30 else None
        rel_err = float(np.linalg.norm(a - b) / norm_b) if norm_b > 1e-30 else None
        records[name] = dict(
            cosine=cosine,
            relative_l2=rel_err,
            norm_value=norm_a,
            norm_reference=norm_b,
            norm_ratio=(norm_a / norm_b) if norm_b > 1e-30 else None,
            passed=(cosine is not None and rel_err is not None
                    and cosine >= min_cosine and rel_err <= max_rel_l2),
        )
    return records
