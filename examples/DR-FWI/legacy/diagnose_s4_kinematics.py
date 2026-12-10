"""S4-D1（深层速度可辨识性二维扫描与梯度审计）与 S4-D2（目标函数时间尺度与质量归一时移诊断）。

只读复用已冻结的 s4-formal Stage 2a 终模与粗网格 6-12 Hz 观测数据，
不修改历史归档，所有 JSON 与图表输出到独立诊断目录。
"""
import argparse
import datetime
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_sc_wsuot_layered_s4 as s4

DEFAULT_SOURCE = SCRIPT_DIR / "data/sc_wsuot_layered_s4/s4-formal-20261205-160313"
DEFAULT_OUT_BASE = SCRIPT_DIR / "data/sc_wsuot_layered_s4"
DV3_GRID = (-100., 0., 100.)
DV4_GRID = (0., 150., 300., 450., 600.)
BATCH = 8


def save_json(path: Path, payload: dict):
    s4.small.save_json(path, payload)


def smoothstep(z: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    t = np.clip((z - edge0) / (edge1 - edge0), 0., 1.)
    return (t * t * (3. - 2. * t)).astype(np.float32)


def layer_masks(z_m: np.ndarray, nx: int):
    """返回第三层 (425-650 m) 与第四层 (650-800 m) 的平滑 2D 扰动掩码 [nz, nx]。"""
    w425 = smoothstep(z_m, 412.5, 437.5)
    w650 = smoothstep(z_m, 637.5, 662.5)
    m3 = np.broadcast_to((w425 * (1. - w650))[:, None], (len(z_m), nx)).copy()
    m4 = np.broadcast_to(w650[:, None], (len(z_m), nx)).copy()
    return m3, m4


def early_window(data: dict, cfg: dict, source: np.ndarray) -> np.ndarray:
    """与 Deep-A 完全一致的早至窗：t_first + t_peak + 0.22 s，末尾 0.08 s 余弦归零。"""
    first = s4.travel_times(data["offset_m"])[0]
    peak = np.argmax(np.abs(source)) * cfg["dt_s"]
    cutoff = first + peak + 0.22
    phase = np.clip((data["t"][None, :, None] - (cutoff[:, None, :] - 0.08)) / 0.08, 0., 1.)
    return (0.5 * (1. + np.cos(np.pi * phase))).astype(np.float32)


def local_first_qc(obs: np.ndarray, syn: np.ndarray, data: dict, cfg: dict, source: np.ndarray):
    """与 run_deep_a.py 同口径的局域物理首波诊断，防止相关峰跳入直达波。"""
    dt = cfg["dt_s"]
    first, _, _, crossover = s4.travel_times(data["offset_m"])
    peak = np.argmax(np.abs(source)) * dt
    shape = first.shape
    lag, score, ratio, fixed_ratio = (np.full(shape, np.nan) for _ in range(4))
    chi = np.full(shape, np.nan)
    reference = np.zeros(shape, bool)
    early = early_window(data, cfg, source)
    for shot, receiver in np.argwhere(data["offset_m"] >= 2805.):
        center = round((first[shot, receiver] + peak) / dt)
        a, b = center - round(0.060 / dt), center + round(0.085 / dt) + 1
        ref = obs[shot, a:b, receiver].astype(np.float64)
        norm = np.linalg.norm(ref)
        if a < 0 or b > cfg["nt"] or norm < 1e-3 * np.linalg.norm(obs[shot, :, receiver]):
            continue
        reference[shot, receiver] = True
        fixed_ratio[shot, receiver] = np.linalg.norm(syn[shot, a:b, receiver]) / max(norm, 1e-30)
        direct = data["offset_m"][shot, receiver] / s4.SPEEDS[0] + peak
        low = -round(0.060 / dt)
        high = min(round(0.180 / dt), int(np.floor((direct - 0.060 - center * dt) / dt)))
        lo, hi = max(0, a + low), min(cfg["nt"], b + high)
        trial = syn[shot, lo:hi, receiver].astype(np.float64)
        if len(trial) < len(ref):
            continue
        denom = norm * np.sqrt(np.maximum(np.convolve(trial ** 2, np.ones(len(ref)), mode="valid"), 0.))
        corr = correlate(trial, ref, mode="valid") / np.maximum(denom, 1e-30)
        corr[denom < norm ** 2 * 1e-5] = -1.
        index = int(corr.argmax())
        score[shot, receiver] = corr[index]
        weight = early[shot, :, receiver]
        ratio[shot, receiver] = np.linalg.norm(syn[shot, :, receiver] * weight) / max(
            np.linalg.norm(obs[shot, :, receiver] * weight), 1e-30
        )
        if 0 < index < len(corr) - 1 and corr[index] >= 0.55:
            lag[shot, receiver] = (lo + index - a) * dt
            power = np.abs(np.fft.rfft(ref * np.hanning(len(ref)), n=2048)) ** 2
            frequency = np.fft.rfftfreq(2048, dt)
            band = (frequency >= 6.) & (frequency <= 12.)
            effective = float(np.dot(frequency[band], power[band]) / power[band].sum())
            chi[shot, receiver] = 2. * effective * abs(lag[shot, receiver])
    refs = reference & (data["offset_m"] >= 2805.)
    matched = refs & np.isfinite(chi)
    n = int(refs.sum())
    amplitudes = ratio[refs & np.isfinite(ratio)]
    fixed_amplitudes = fixed_ratio[refs & np.isfinite(fixed_ratio)]
    return dict(
        reference=n,
        matched=int(matched.sum()),
        unresolved_fraction=float((n - int((matched & (chi < 1.)).sum())) / n) if n else None,
        median_abs_lag_ms=float(np.median(np.abs(lag[matched])) * 1000.) if matched.any() else None,
        median_signed_lag_ms=float(np.median(lag[matched]) * 1000.) if matched.any() else None,
        median_early_window_rms_ratio=float(np.median(amplitudes)) if len(amplitudes) else None,
        median_fixed_first_window_rms_ratio=float(np.median(fixed_amplitudes)) if len(fixed_amplitudes) else None,
        within_15ms_fraction=float((matched & (np.abs(lag) < 0.015)).sum() / n) if n else None,
    )


class DiagnosticWS(s4.imaging.Misfit_WS_dUOT):
    """扩展 WS-dUOT 用于机制诊断：支持全局道逆质量归一与单道散射分布自归一。"""

    def __init__(self, *args, normalize_mass: bool = False, global_denominator: float = None,
                 external_trace_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalize_mass = normalize_mass
        self.global_denominator = global_denominator
        self.external_trace_weights = external_trace_weights

    def scattering_weights(self, waveform):
        weights, times = super().scattering_weights(waveform)
        if self.normalize_mass:
            # 单道各频带散射分布自归一到总质量 1（保留光滑地板），剥离振幅亏空惩罚，聚焦纯走时/包络输运。
            mass = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            weights = (weights / mass).clamp_min(1e-7)
        return weights, times

    def _trace_weights(self, observed_scattering, obs):
        if self.external_trace_weights is not None:
            return self.external_trace_weights.to(device=obs.device, dtype=obs.dtype)
        active = obs.abs().amax(dim=1).reshape(-1) > 0
        inverse = torch.where(active, (observed_scattering.sum(dim=(1, 2)) + self.amplitude_floor).reciprocal(), 0.)
        denom = self.global_denominator if self.global_denominator is not None else inverse.sum().clamp_min(1.)
        return inverse / denom


def compute_global_ws_denom(obs_t: torch.Tensor, window_t: torch.Tensor, mask_np: np.ndarray,
                            cfg: dict, ws_kwargs: dict, device: str) -> float:
    probe = DiagnosticWS(cfg["dt_s"], **ws_kwargs)
    total = 0.
    active_shots = np.flatnonzero(mask_np.any(axis=1))
    with torch.no_grad():
        for start in range(0, len(active_shots), BATCH):
            ids = active_shots[start:start + BATCH]
            lm = torch.as_tensor(mask_np[ids], device=device)
            target = (obs_t[ids] * window_t[ids]).contiguous()
            packed = target.transpose(1, 2)[lm].T.unsqueeze(0)
            sc, _ = probe.scattering_weights(packed)
            total += float((sc.sum(dim=(1, 2)) + probe.amplitude_floor).reciprocal().double().sum())
    return total


def eval_ws_on_gather(syn_np: np.ndarray, obs_t: torch.Tensor, window_t: torch.Tensor,
                      mask_np: np.ndarray, cfg: dict, ws_kwargs: dict, device: str,
                      *, trace_weight_map: np.ndarray = None, global_denom: float = None,
                      use_window: bool = True) -> dict:
    """无梯度全炮评估某种 WS 变体的总目标值与 Sinkhorn 统计。"""
    active_shots = np.flatnonzero(mask_np.any(axis=1))
    total_loss, max_res, max_it = 0., 0., 0
    with torch.no_grad():
        for start in range(0, len(active_shots), BATCH):
            ids = active_shots[start:start + BATCH]
            syn_b = torch.as_tensor(syn_np[ids], device=device)
            obs_b = obs_t[ids]
            if use_window:
                w = window_t[ids]
                syn_b = syn_b * w
                obs_b = obs_b * w
            ext_w = None
            if trace_weight_map is not None:
                ext_w = torch.as_tensor(trace_weight_map[ids][mask_np[ids]], device=device, dtype=torch.float32)
            loss_fn = DiagnosticWS(
                cfg["dt_s"],
                trace_mask=mask_np[ids],
                global_denominator=global_denom,
                external_trace_weights=ext_w,
                **ws_kwargs,
            )
            val = loss_fn.forward(syn_b, obs_b)
            total_loss += float(val)
            max_res = max(max_res, float(loss_fn.last_residual or 0.))
            max_it = max(max_it, int(loss_fn.last_iterations or 0))
    return dict(loss=total_loss, max_residual_s2=max_res, max_iterations=max_it)


def eval_l2_metrics(syn_np: np.ndarray, obs_np: np.ndarray, early_np: np.ndarray,
                    data: dict, cfg: dict, source: np.ndarray) -> dict:
    """计算早至窗超长偏移逐道归一 L2、四段偏移均衡全道 L2 及近偏移基底反射窗 L2。"""
    dt = cfg["dt_s"]
    peak = np.argmax(np.abs(source)) * dt
    off = data["offset_m"]
    first_t, refls, crit, xover = s4.travel_times(off)
    # 1. Early-window ultra-long trace-normalized L2
    obs_e = (obs_np * early_np).astype(np.float64)
    syn_e = (syn_np * early_np).astype(np.float64)
    e_ultra = dt * np.sum(obs_e ** 2, axis=1)
    m_ultra = (off >= 2805.) & (e_ultra > 0.)
    diff_e = dt * np.sum((syn_e - obs_e) ** 2, axis=1)
    l2_early_ultra = float(0.5 * np.mean(diff_e[m_ultra] / e_ultra[m_ultra]))

    # 2. 4-bin balanced full-trace L2
    e_full = dt * np.sum(obs_np.astype(np.float64) ** 2, axis=1)
    diff_full = dt * np.sum((syn_np.astype(np.float64) - obs_np.astype(np.float64)) ** 2, axis=1)
    edges = (0., 600., crit, xover, float("inf"))
    l2_bal = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (off >= lo) & (off < hi)
        l2_bal += 0.5 * float(diff_full[sel].sum() / (4. * max(e_full[sel].sum(), 1e-30)))

    # 3. Near-offset (<600 m) isolated basement reflection window L2
    basement = refls[-1]
    isolated = (off < 600.) & np.isfinite(basement) & (np.abs(first_t - basement) >= 0.145) & (
        np.abs(refls[-2] - basement) >= 0.145
    )
    b_num, b_den = 0., 0.
    for s, r in np.argwhere(isolated):
        # 保留理论反射附近 [-60, +120] ms
        t_c = basement[s, r] + peak
        a = max(0, round((t_c - 0.060) / dt))
        b = min(cfg["nt"], round((t_c + 0.120) / dt) + 1)
        o_seg = obs_np[s, a:b, r].astype(np.float64)
        s_seg = syn_np[s, a:b, r].astype(np.float64)
        b_num += float(np.sum((s_seg - o_seg) ** 2))
        b_den += float(np.sum(o_seg ** 2))
    l2_basement_win = float(0.5 * b_num / max(b_den, 1e-30))
    return dict(
        l2_early_ultra=l2_early_ultra,
        l2_balanced_all=l2_bal,
        l2_basement_win=l2_basement_win,
    )


def audit_start_gradients(vp_start: np.ndarray, data: dict, cfg: dict, obs_t: torch.Tensor,
                          window_t: torch.Tensor, source: np.ndarray, m3: np.ndarray, m4: np.ndarray,
                          device: str, ws_denoms: dict, far_weight_map: np.ndarray) -> dict:
    """在起点 (δv3=0, δv4=0) 计算各候选目标的真实全炮物理梯度与分深方向统计。"""
    off = data["offset_m"]
    z = data["z_m"]
    x = data["x_m"]
    core = (x >= 1600.) & (x < 3200.)
    m_ultra = off >= 2805.
    m_far = off >= s4.travel_times(off)[2]
    dt = cfg["dt_s"]

    # 预计算早至窗超长偏移道归一 L2 权重
    obs_e = (obs_t * window_t).detach().cpu().numpy().astype(np.float64)
    e_u = dt * np.sum(obs_e ** 2, axis=1)
    l2_w = np.zeros_like(e_u, dtype=np.float32)
    act = m_ultra & (e_u > 0.)
    l2_w[act] = (1. / (e_u[act] * act.sum())).astype(np.float32)
    l2_w_t = torch.as_tensor(l2_w, device=device)

    specs = [
        ("ws_unbal_rho009_ultra", m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=False, rho=0.09), ws_denoms["rho009"], None, False),
        ("ws_unbal_rho001_ultra", m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=False, rho=0.01), ws_denoms["rho001"], None, False),
        ("ws_normmass_rho009_ultra", m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=True, rho=0.09), ws_denoms["normmass"], None, False),
        ("ws_normmass_j4_b8_ultra", m_ultra, dict(s4.wide.WS_CONFIG, J=4, time_bin=8, trace_normalize=True, normalize_mass=True, rho=0.09), ws_denoms["normmass_j4_b8"], None, False),
        ("ws_normmass_far_balanced", m_far, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=True, rho=0.09), None, far_weight_map, False),
        ("l2_early_ultra", m_ultra, None, None, None, True),
    ]

    results = {}
    for name, mask_np, ws_kw, g_denom, ext_map, is_l2 in specs:
        t0 = time.monotonic()
        model = s4.ScaledGrid(vp_start, data["rho"], cfg, np.ones((cfg["nz"], 1), np.float32), device)
        prop = s4.imaging.make_propagator(model, s4.imaging.make_survey(data, cfg, source), device, config=cfg)
        prop.record_velocity = False
        active_shots = np.flatnonzero(mask_np.any(axis=1))
        model.zero_grad(set_to_none=True)
        g_acc = torch.zeros_like(model.vp)
        total_loss = 0.
        for start in range(0, len(active_shots), BATCH):
            ids = active_shots[start:start + BATCH]
            fields = prop.forward(shot_index=ids, checkpoint_segments=24)
            model.vp.retain_grad()
            w = window_t[ids]
            syn_w = fields["p"] * w
            obs_w = obs_t[ids] * w
            if is_l2:
                val = 0.5 * dt * ((syn_w - obs_w).square() * l2_w_t[ids, None, :]).sum()
            else:
                ext_w = None
                if ext_map is not None:
                    ext_w = torch.as_tensor(ext_map[ids][mask_np[ids]], device=device, dtype=torch.float32)
                loss_fn = DiagnosticWS(
                    dt,
                    trace_mask=mask_np[ids],
                    global_denominator=g_denom,
                    external_trace_weights=ext_w,
                    **ws_kw,
                )
                val = loss_fn.forward(syn_w, obs_w)
            val.backward()
            g_acc += model.vp.grad.detach()
            total_loss += float(val.detach())
        g = g_acc.cpu().numpy().astype(np.float64)
        # 下降方向为 -g：正值表示推动 Vp 升高。
        gnorm = max(float(np.linalg.norm(g)), 1e-30)
        cos_m3 = float(np.sum(-g * m3) / (gnorm * np.linalg.norm(m3)))
        cos_m4 = float(np.sum(-g * m4) / (gnorm * np.linalg.norm(m4)))
        bands = {}
        for bname, zlo, zhi in (("425_550", 425., 550.), ("550_650", 550., 650.),
                                ("650_725", 650., 725.), ("725_800", 725., 800.), ("650_800", 650., 800.)):
            zm = ((z >= zlo) & (z < zhi))[:, None] & core
            sub = -g[zm]
            bands[bname] = dict(
                mean_descent=float(sub.mean()),
                frac_vp_up=float((sub > 0.).mean()),
                norm_fraction=float(np.linalg.norm(sub) / gnorm),
            )
        results[name] = dict(
            loss=total_loss,
            seconds=time.monotonic() - t0,
            descent_dot_M3=float(np.sum(-g * m3)),
            descent_dot_M4=float(np.sum(-g * m4)),
            descent_cos_M3=cos_m3,
            descent_cos_M4=cos_m4,
            core_depth_bands=bands,
        )
        print(
            f"[D1 Grad] {name:26s} | cos(-g,M3)={cos_m3:+.3f} cos(-g,M4)={cos_m4:+.3f} | "
            f"650-725 up={bands['650_725']['frac_vp_up']*100:5.1f}% | "
            f"650-800 up={bands['650_800']['frac_vp_up']*100:5.1f}% | {results[name]['seconds']:.1f}s",
            flush=True,
        )
        del model, prop
        torch.cuda.empty_cache()
    return results


def plot_d1(records: list, out_path: Path):
    dv3_vals = list(DV3_GRID)
    dv4_vals = list(DV4_GRID)
    grid_shape = (len(dv3_vals), len(dv4_vals))
    lookup = {(r["dv3"], r["dv4"]): r for r in records}

    panels = [
        ("ws_unbal_rho009_ultra", "WS-dUOT (unbal, rho=0.09, >=2805m)", lambda r: r["objectives"]["ws_unbal_rho009_ultra"]["loss"]),
        ("ws_unbal_rho001_ultra", "WS-dUOT (unbal, rho=0.01, >=2805m)", lambda r: r["objectives"]["ws_unbal_rho001_ultra"]["loss"]),
        ("ws_normmass_rho009_ultra", "WS-OT (norm-mass, J=6, >=2805m)", lambda r: r["objectives"]["ws_normmass_rho009_ultra"]["loss"]),
        ("ws_normmass_j4_b8_ultra", "WS-OT (norm-mass, J=4 b=8, >=2805m)", lambda r: r["objectives"]["ws_normmass_j4_b8_ultra"]["loss"]),
        ("ws_normmass_far_balanced", "WS-OT (norm-mass, >=1688m bal)", lambda r: r["objectives"]["ws_normmass_far_balanced"]["loss"]),
        ("l2_early_ultra", "L2 (early-win, >=2805m)", lambda r: r["objectives"]["l2_early_ultra"]),
        ("local_lag", "Local first median |lag| (ms)", lambda r: r["local_first"]["median_abs_lag_ms"]),
        ("early_rms", "Early-win syn/obs RMS ratio", lambda r: r["local_first"]["median_early_window_rms_ratio"]),
        ("basement_unres", "Basement refl unresolved frac", lambda r: r["basement_qc"]["unresolved_fraction"]),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5), constrained_layout=True)
    for ax, (key, title, getter) in zip(axes.flat, panels):
        mat = np.zeros(grid_shape, dtype=np.float64)
        for i, d3 in enumerate(dv3_vals):
            for j, d4 in enumerate(dv4_vals):
                mat[i, j] = getter(lookup[(d3, d4)])
        # 相对起点 (0,0) 归一化展示损失倍率，物理量保持原单位
        is_loss = key not in ("local_lag", "early_rms", "basement_unres")
        disp = mat / max(mat[dv3_vals.index(0.), dv4_vals.index(0.)], 1e-30) if is_loss else mat
        im = ax.imshow(disp, origin="lower", aspect="auto", cmap="viridis_r" if is_loss else "coolwarm")
        ax.set_xticks(range(len(dv4_vals)))
        ax.set_xticklabels([f"{int(v):+d}" for v in dv4_vals])
        ax.set_yticks(range(len(dv3_vals)))
        ax.set_yticklabels([f"{int(v):+d}" for v in dv3_vals])
        ax.set_xlabel("dv4 (650-800 m, m/s)")
        ax.set_ylabel("dv3 (425-650 m, m/s)")
        ax.set_title(title + (" [rel to (0,0)]" if is_loss else ""), fontsize=10)
        for i in range(len(dv3_vals)):
            for j in range(len(dv4_vals)):
                val = disp[i, j]
                txt = f"{val:.3f}" if is_loss else (f"{val:.1f}" if key == "local_lag" else f"{val:.2f}")
                ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.35, lw=0))
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("S4-D1: 2D Deep Velocity Identifiability Landscape (Stage 2a WS-dUOT background)", fontsize=13)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_d1(source_dir: Path, out_dir: Path, device: str):
    """执行 S4-D1：15 点二维扰动扫描 + 起点多目标梯度方向审计。"""
    t_start = time.monotonic()
    s4.BATCH = BATCH
    data, cfg, obs, source = s4.band_inputs(source_dir, False, 12, False)
    vp_start = np.load(source_dir / "stage2a/cnn_ws_duot/final.npz")["vp"].astype(np.float32)
    m3, m4 = layer_masks(data["z_m"], cfg["nx"])
    early_np = early_window(data, cfg, source)
    obs_t = torch.as_tensor(obs, device=device)
    window_t = torch.as_tensor(early_np, device=device)

    off = data["offset_m"]
    _, _, crit, xover = s4.travel_times(off)
    m_ultra = off >= 2805.
    m_far = off >= crit
    # 1688-2805 m 与 >=2805 m 1:1 组间均衡权图（用于验证加入第三层辅助约束）
    m_mid = (off >= crit) & (off < 2805.)
    far_weight_map = np.zeros_like(off, dtype=np.float32)
    far_weight_map[m_mid] = 0.5 / max(int(m_mid.sum()), 1)
    far_weight_map[m_ultra] = 0.5 / max(int(m_ultra.sum()), 1)

    ws_specs = {
        "ws_unbal_rho009_ultra": (m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=False, rho=0.09), None),
        "ws_unbal_rho001_ultra": (m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=False, rho=0.01), None),
        "ws_normmass_rho009_ultra": (m_ultra, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=True, rho=0.09), None),
        "ws_normmass_j4_b8_ultra": (m_ultra, dict(s4.wide.WS_CONFIG, J=4, time_bin=8, trace_normalize=True, normalize_mass=True, rho=0.09), None),
        "ws_normmass_far_balanced": (m_far, dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=True, rho=0.09), far_weight_map),
    }
    ws_denoms = {}
    for key, (mask_np, kw, ext_map) in ws_specs.items():
        if ext_map is None:
            ws_denoms[key] = compute_global_ws_denom(obs_t, window_t, mask_np, cfg, kw, device)
        else:
            ws_denoms[key] = None

    records = []
    cached_syn = {}
    masks = s4.region_masks(data)
    print(f"=== 开始 S4-D1 二维扫描 ({len(DV3_GRID)}x{len(DV4_GRID)}={len(DV3_GRID)*len(DV4_GRID)} 点, device={device}) ===", flush=True)
    for dv3 in DV3_GRID:
        for dv4 in DV4_GRID:
            t0 = time.monotonic()
            vp = np.clip(vp_start + dv3 * m3 + dv4 * m4, 1300., 3300.).astype(np.float32)
            syn, _ = s4.propagated(vp, data, cfg, source, device)
            if dv3 == 0. and dv4 in (0., 300., 600.):
                cached_syn[f"syn_dv4_{int(dv4)}"] = syn.astype(np.float32)
            objectives = {}
            for key, (mask_np, kw, ext_map) in ws_specs.items():
                objectives[key] = eval_ws_on_gather(
                    syn, obs_t, window_t, mask_np, cfg, kw, device,
                    trace_weight_map=ext_map, global_denom=ws_denoms[key], use_window=True
                )
            objectives.update(eval_l2_metrics(syn, obs, early_np, data, cfg, source))
            loc = local_first_qc(obs, syn, data, cfg, source)
            audit, _ = s4.wave_qc(obs, syn, data, cfg, source, 12)
            mstats = s4.model_metrics(vp, data, masks)
            rec = dict(
                dv3=dv3, dv4=dv4, seconds=time.monotonic() - t0,
                objectives=objectives,
                local_first=loc,
                basement_qc=audit["basement"]["all"],
                first_bin2_qc=audit["first"]["2"],
                first_bin3_audit_qc=audit["first"]["3"],
                core_425_650=mstats["regions"]["core_425_650"],
                core_650_800=mstats["regions"]["core_650_800"],
                jump650_m_s=mstats["interfaces"]["650"]["jump_m_s"],
            )
            records.append(rec)
            print(
                f"  (dv3={dv3:+4.0f}, dv4={dv4:+4.0f}) | unbal09={objectives['ws_unbal_rho009_ultra']['loss']:.5e} "
                f"normM={objectives['ws_normmass_rho009_ultra']['loss']:.5e} "
                f"l2_u={objectives['l2_early_ultra']:.4f} | "
                f"lag={loc['median_signed_lag_ms']:+5.1f}ms unres={loc['unresolved_fraction']*100:5.1f}% "
                f"rmsR={loc['median_early_window_rms_ratio']:.2f} "
                f"base_unres={audit['basement']['all']['unresolved_fraction']*100:5.1f}% | {rec['seconds']:.1f}s",
                flush=True,
            )

    # 缓存代表性合成炮集供 D2 复用（不重跑正演）
    s4.small.save_npz(out_dir / "d1_cached_syn.npz", **cached_syn)

    print("\n=== S4-D1 起点 (0, 0) 全炮物理梯度方向审计 ===", flush=True)
    denom_aliases = dict(
        rho009=ws_denoms["ws_unbal_rho009_ultra"],
        rho001=ws_denoms["ws_unbal_rho001_ultra"],
        normmass=ws_denoms["ws_normmass_rho009_ultra"],
        normmass_j4_b8=ws_denoms["ws_normmass_j4_b8_ultra"],
    )
    grad_audit = audit_start_gradients(
        vp_start, data, cfg, obs_t, window_t, source, m3, m4, device, denom_aliases, far_weight_map
    )

    payload = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_dir=str(source_dir),
        dv3_grid=list(DV3_GRID),
        dv4_grid=list(DV4_GRID),
        total_seconds=time.monotonic() - t_start,
        records=records,
        start_gradient_audit=grad_audit,
    )
    save_json(out_dir / "d1_scan.json", payload)
    plot_d1(records, out_dir / "d1_landscape.png")
    print(f"S4-D1 完成，总耗时 {payload['total_seconds']:.1f}s -> {out_dir / 'd1_scan.json'}", flush=True)
    return payload


def shift_traces(traces: np.ndarray, shift_samples: int) -> np.ndarray:
    """沿时间轴（axis=1）平移 [N, nt]，越界零填充。正值表示延后，负值表示提前。"""
    out = np.zeros_like(traces)
    if shift_samples == 0:
        out[:] = traces
    elif shift_samples > 0:
        out[:, shift_samples:] = traces[:, :-shift_samples]
    else:
        s = -shift_samples
        out[:, :-s] = traces[:, s:]
    return out


def analyze_shift_curve(shifts_ms: np.ndarray, losses: np.ndarray, target_min_ms: float) -> dict:
    idx_min = int(np.argmin(losses))
    min_ms = float(shifts_ms[idx_min])
    # 在 lag=+95ms 对应方向：对于 shifted_obs（参考零点在 0 ms），在 +96 ms 处 dL/d(shift) 应 > 0（推动回退到 0 ms）；
    # 对于 shifted_syn（当前滞后约 +95 ms，需提前 -95 ms 对齐），在 shift=0 ms 处 dL/d(shift) 应 > 0（使 shift 往负方向走、即波包提前！）。
    zero_idx = int(np.argmin(np.abs(shifts_ms - 0.)))
    p96_idx = int(np.argmin(np.abs(shifts_ms - 96.)))
    slope_at_0 = float((losses[zero_idx + 1] - losses[zero_idx - 1]) / (shifts_ms[zero_idx + 1] - shifts_ms[zero_idx - 1]))
    slope_at_p96 = float((losses[p96_idx + 1] - losses[p96_idx - 1]) / (shifts_ms[p96_idx + 1] - shifts_ms[p96_idx - 1]))
    # 计算以 min_ms 为中心的严格单调捕获区间 [left_ms, right_ms]
    left = idx_min
    while left > 0 and losses[left - 1] >= losses[left]:
        left -= 1
    right = idx_min
    while right < len(losses) - 1 and losses[right + 1] >= losses[right]:
        right += 1
    return dict(
        min_shift_ms=min_ms,
        min_error_vs_expected_ms=float(min_ms - target_min_ms),
        slope_at_0ms=slope_at_0,
        slope_at_p96ms=slope_at_p96,
        capture_range_ms=[float(shifts_ms[left]), float(shifts_ms[right])],
        capture_width_ms=float(shifts_ms[right] - shifts_ms[left]),
        loss_at_0ms=float(losses[zero_idx]),
        loss_at_min=float(losses[idx_min]),
    )


def run_d2(source_dir: Path, out_dir: Path, device: str):
    """执行 S4-D2：代表性超长偏移道时移扫描（人工平移观测 + 平移实际合成波形）。"""
    t_start = time.monotonic()
    data, cfg, obs, source = s4.band_inputs(source_dir, False, 12, False)
    early_np = early_window(data, cfg, source)
    cached_path = out_dir / "d1_cached_syn.npz"
    if not cached_path.exists():
        raise RuntimeError(f"缺少 D1 缓存炮集 {cached_path}，请先运行 d1 或 all")
    cached = np.load(cached_path)
    syn_0 = cached["syn_dv4_0"]
    syn_300 = cached["syn_dv4_300"]
    syn_600 = cached["syn_dv4_600"]

    # 选取 10 条代表性超长偏移道：左右两侧炮（0, 4, 43, 47）覆盖 2900~4500 m
    off = data["offset_m"]
    pairs = []
    for shot, target_offsets in ((0, (2950., 3500., 4100., 4550.)),
                                 (4, (3300., 3900.)),
                                 (43, (3300., 3900.)),
                                 (47, (2950., 4300.))):
        for toff in target_offsets:
            r = int(np.argmin(np.abs(off[shot] - toff)))
            pairs.append((shot, r, float(off[shot, r])))

    obs_sel = np.stack([obs[s, :, r] * early_np[s, :, r] for s, r, _ in pairs], axis=0).astype(np.float32)  # [N, nt]
    syn0_sel = np.stack([syn_0[s, :, r] * early_np[s, :, r] for s, r, _ in pairs], axis=0).astype(np.float32)
    syn300_sel = np.stack([syn_300[s, :, r] * early_np[s, :, r] for s, r, _ in pairs], axis=0).astype(np.float32)
    syn600_sel = np.stack([syn_600[s, :, r] * early_np[s, :, r] for s, r, _ in pairs], axis=0).astype(np.float32)

    # 测量选出道的真实局域滞后作为预期对齐参考
    dt = cfg["dt_s"]
    step_samples = 2  # 3.0 ms
    shift_samples = np.arange(-134, 135, step_samples)  # -201 .. +201 ms
    shifts_ms = (shift_samples * dt * 1000.).astype(np.float64)

    regimes = [
        ("shifted_obs_vs_obs", obs_sel, 0.0),
        ("shifted_syn0_vs_obs", syn0_sel, -95.0),
        ("shifted_syn300_vs_obs", syn300_sel, -40.0),
        ("shifted_syn600_vs_obs", syn600_sel, 0.0),
    ]

    configs = [("l2_trace_norm", None)]
    for mode, rho, norm_mass in (
        ("unbal_rho009", 0.09, False),
        ("unbal_rho001", 0.01, False),
        ("normmass_rho009", 0.09, True),
    ):
        for J in (4, 5, 6):
            for tbin in (8, 12, 18):
                configs.append((f"{mode}_J{J}_b{tbin}", dict(J=J, time_bin=tbin, rho=rho, normalize_mass=norm_mass)))

    obs_t = torch.as_tensor(obs_sel.T[None, :, :], device=device)  # [1, nt, N]
    obs_energy = torch.sum(obs_t.double() ** 2, dim=1)  # [1, N]

    print(f"=== 开始 S4-D2 时移地形扫描 ({len(regimes)} 组波形 x {len(configs)} 配置 x {len(shifts_ms)} 移位) ===", flush=True)
    summary = {}
    curves = {}
    with torch.no_grad():
        for rname, base_traces, expected_ms in regimes:
            # 预构建全部移位张量 [S, nt, N]
            shifted_all = np.stack([shift_traces(base_traces, int(sh)).T for sh in shift_samples], axis=0)  # [S, nt, N]
            shifted_t = torch.as_tensor(shifted_all, device=device)
            obs_rep = obs_t.expand(len(shift_samples), -1, -1).contiguous()
            summary[rname] = {}
            curves[rname] = {}

            for cname, kw in configs:
                if kw is None:
                    diff_e = torch.sum((shifted_t.double() - obs_rep.double()) ** 2, dim=1)  # [S, N]
                    vals = (0.5 * (diff_e / obs_energy.clamp_min(1e-30)).mean(dim=1)).cpu().numpy()
                else:
                    loss_fn = DiagnosticWS(
                        dt,
                        frequencies=s4.wide.WS_CONFIG["frequencies"],
                        J=kw["J"],
                        epsilon=s4.wide.WS_CONFIG["epsilon"],
                        rho=kw["rho"],
                        time_bin=kw["time_bin"],
                        chunk_size=128,
                        max_iter=256,
                        tolerance=1e-5,
                        cache_observed=False,
                        trace_normalize=True,
                        normalize_mass=kw["normalize_mass"],
                    )
                    # 逐移位评估或分批评估（一次批量计算全部 S*N 道，极快！）
                    # trace_losses 返回 [S, N]，按移位 S 各自独立对 N 道取均值（对 trace_normalize 关闭跨 S 耦合）
                    loss_fn.trace_normalize = False
                    tl = loss_fn.trace_losses(shifted_t, obs_rep)  # [S, N]
                    if not kw["normalize_mass"]:
                        # 按观测固定每道散射质量倒数加权，与 GlobalNormalizedWS 完全一致
                        b_w, _ = loss_fn.scattering_weights(obs_t)
                        inv = (b_w.sum(dim=(1, 2)) + loss_fn.amplitude_floor).reciprocal()
                        w_tr = (inv / inv.sum()).to(tl.dtype)
                        vals = (tl * w_tr[None, :]).sum(dim=1).cpu().numpy()
                    else:
                        vals = tl.mean(dim=1).cpu().numpy()
                stats = analyze_shift_curve(shifts_ms, vals, expected_ms)
                summary[rname][cname] = stats
                curves[rname][cname] = vals.tolist()
            # 打印关键配置对照
            print(f"\n  [{rname}] (expected min ≈ {expected_ms:+.0f} ms):", flush=True)
            for cname in ("l2_trace_norm", "unbal_rho009_J6_b18", "unbal_rho009_J4_b8",
                          "unbal_rho001_J6_b18", "unbal_rho001_J4_b8",
                          "normmass_rho009_J6_b18", "normmass_rho009_J5_b12", "normmass_rho009_J4_b8"):
                st = summary[rname][cname]
                print(
                    f"    {cname:24s} | min={st['min_shift_ms']:+6.1f}ms | slope@0={st['slope_at_0ms']:+.2e} "
                    f"slope@+96={st['slope_at_p96ms']:+.2e} | capture=[{st['capture_range_ms'][0]:+.0f}, {st['capture_range_ms'][1]:+.0f}]ms",
                    flush=True,
                )

    payload = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_dir=str(source_dir),
        selected_traces=[dict(shot=s, receiver=r, offset_m=o) for s, r, o in pairs],
        shifts_ms=shifts_ms.tolist(),
        total_seconds=time.monotonic() - t_start,
        summary=summary,
        curves=curves,
    )
    save_json(out_dir / "d2_timescale.json", payload)

    # 绘制对比曲线（2x2：4 种波形情景，每种展示关键配置归一化曲线）
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    highlight = [
        ("l2_trace_norm", "L2 (trace-norm)", "--", "tab:gray"),
        ("unbal_rho009_J6_b18", "Unbal rho=0.09 J6 b18 (current)", "-", "tab:red"),
        ("unbal_rho009_J4_b8", "Unbal rho=0.09 J4 b8", "-.", "tab:orange"),
        ("unbal_rho001_J4_b8", "Unbal rho=0.01 J4 b8", ":", "tab:purple"),
        ("normmass_rho009_J6_b18", "NormMass J6 b18", "-", "tab:blue"),
        ("normmass_rho009_J5_b12", "NormMass J5 b12", "-.", "tab:cyan"),
        ("normmass_rho009_J4_b8", "NormMass J4 b8", "-", "tab:green"),
    ]
    for ax, (rname, _, expected_ms) in zip(axes.flat, regimes):
        for cname, label, ls, color in highlight:
            y = np.asarray(curves[rname][cname], dtype=np.float64)
            y_norm = (y - y.min()) / max(y.max() - y.min(), 1e-30)
            ax.plot(shifts_ms, y_norm, ls=ls, color=color, lw=1.8, label=label)
        ax.axvline(0., color="black", lw=0.9, ls=":")
        if expected_ms != 0.:
            ax.axvline(expected_ms, color="green", lw=1.0, ls="--", alpha=0.6)
        ax.set(title=f"{rname} (expected align ≈ {expected_ms:+.0f} ms)", xlabel="Shift applied to trial (ms)",
               ylabel="Normalized misfit [0, 1]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("S4-D2: Time-Shift Misfit Landscapes (Artificial & Real Synthetic Ultra-Long Traces)", fontsize=13)
    fig.savefig(out_dir / "d2_curves.png", dpi=160)
    plt.close(fig)
    print(f"S4-D2 完成，总耗时 {payload['total_seconds']:.1f}s -> {out_dir / 'd2_timescale.json'}", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("d1", "d2", "all"))
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    out_dir = args.out
    if out_dir is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = DEFAULT_OUT_BASE / f"s4-diag-{stamp}"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    if args.mode in ("d1", "all"):
        run_d1(args.source.resolve(), out_dir, args.device)
    if args.mode in ("d2", "all"):
        run_d2(args.source.resolve(), out_dir, args.device)


if __name__ == "__main__":
    main()
