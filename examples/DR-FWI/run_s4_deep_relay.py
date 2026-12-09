"""S4 深部背景接力反演（D3-A 质量自归一 WS-OT + 门控 D3-B 全偏移均衡 L2+TV）。

基于 S4-D1 / S4-D2 诊断结论：
- D3-A 使用 normalize_mass=True 的 WS-OT，彻底消除非平衡质量亏空在 v4≈v3 处造成的势垒；
- 联合 offset >= 1688 m（1688-2805 m 与 >=2805 m 1:1 组间均衡全局权重）早至窗，
  配合 575-650 m 平滑余弦深度掩码与单次 nearest 平滑，保护已收敛的 0-575 m 并集中拉升 650-800 m；
- 仅当 D3-A 达到运动学放行条件后，自动进入 D3-B 全偏移四段均衡 L2+TV 精修基底反射与第三层残差。
"""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import run_sc_wsuot_layered_s4 as s4

DEFAULT_SOURCE = SCRIPT_DIR / "data/sc_wsuot_layered_s4/s4-formal-20261205-160313"
DEFAULT_OUT_BASE = SCRIPT_DIR / "data/sc_wsuot_layered_s4"
BATCH = 8
D3A_UPDATES = 80
D3A_LR_START = 12.0
D3A_LR_END = 5.0
D3B_UPDATES = 40
D3B_LR_START = 8.0
D3B_LR_END = 1.5
ADAM_EPS = 1e-12
WS_D3A = dict(s4.wide.WS_CONFIG, trace_normalize=True, normalize_mass=True)
save_json, save_npz = s4.small.save_json, s4.small.save_npz


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_status(root: Path, status: str, **extra):
    save_json(root / "run_status.json", dict(state=status, pid=os.getpid(), utc=now(), **extra))


def smoothstep(z: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    t = np.clip((z - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def depth_weight_mask(z_m: np.ndarray, nx: int, z_lo: float = 575.0, z_hi: float = 650.0) -> np.ndarray:
    """平滑余弦深度权：z<=575 m 严格为 0，575-650 m 平滑升至 1，z>=650 m 为 1。"""
    w = smoothstep(z_m, z_lo, z_hi)
    return np.broadcast_to(w[:, None], (len(z_m), nx)).copy()


def early_window(data: dict, cfg: dict, source: np.ndarray) -> np.ndarray:
    """理论首波 + 子波峰 + 0.22 s 截止，末尾 0.08 s 余弦归零，切除晚到直达波。"""
    first = s4.travel_times(data["offset_m"])[0]
    peak = np.argmax(np.abs(source)) * cfg["dt_s"]
    cutoff = first + peak + 0.22
    phase = np.clip((data["t"][None, :, None] - (cutoff[:, None, :] - 0.08)) / 0.08, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * phase))).astype(np.float32)


def balanced_far_weights(offset_m: np.ndarray) -> np.ndarray:
    """构造 1688-2805 m 与 >=2805 m 1:1 组间均衡的全局道权重，消除炮批划分依赖。"""
    _, _, crit, _ = s4.travel_times(offset_m)
    m_mid = (offset_m >= crit) & (offset_m < 2805.0)
    m_ultra = offset_m >= 2805.0
    if not (m_mid.any() and m_ultra.any()):
        raise RuntimeError("有效中远或超长偏移道为空")
    w = np.zeros_like(offset_m, dtype=np.float32)
    w[m_mid] = 0.5 / float(m_mid.sum())
    w[m_ultra] = 0.5 / float(m_ultra.sum())
    return w


def balanced_l2_weights(obs: np.ndarray, data: dict, cfg: dict) -> np.ndarray:
    """四段偏移距总能量 1:1:1:1 均衡的全局 L2 权重，避免近偏移淹没深层信号。"""
    energy = cfg["dt_s"] * np.square(obs.astype(np.float64)).sum(axis=1)
    off = data["offset_m"]
    _, _, crit, xover = s4.travel_times(off)
    edges = (0.0, 600.0, crit, xover, float("inf"))
    w = np.zeros_like(energy, dtype=np.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (off >= lo) & (off < hi)
        mass = float(energy[sel].sum())
        if mass <= 0.0 or not math.isfinite(mass):
            raise RuntimeError(f"偏移分箱 [{lo}, {hi}) 无有效观测能量")
        w[sel] = 1.0 / (4.0 * mass)
    return w.astype(np.float32)


class GlobalWeightedWS(s4.imaging.Misfit_WS_dUOT):
    """复用核心 Misfit_WS_dUOT(normalize_mass=True)，支持外部固定全局道权重。"""

    def __init__(self, *args, external_trace_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.external_trace_weights = external_trace_weights

    def _trace_weights(self, observed_scattering, obs):
        if self.external_trace_weights is not None:
            return self.external_trace_weights.to(device=obs.device, dtype=obs.dtype)
        return super()._trace_weights(observed_scattering, obs)


def local_first_qc(obs: np.ndarray, syn: np.ndarray, data: dict, cfg: dict, source: np.ndarray):
    """局域物理首波诊断（与 Deep-A 同口径）：不允许相关峰中心跳入晚到直达波。"""
    dt = cfg["dt_s"]
    first, _, _, crossover = s4.travel_times(data["offset_m"])
    peak = np.argmax(np.abs(source)) * dt
    shape = first.shape
    lag, score, ratio, fixed_ratio = (np.full(shape, np.nan) for _ in range(4))
    chi = np.full(shape, np.nan)
    reference = np.zeros(shape, bool)
    early = early_window(data, cfg, source)
    for shot, receiver in np.argwhere(data["offset_m"] >= 2805.0):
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
        denom = norm * np.sqrt(np.maximum(np.convolve(trial ** 2, np.ones(len(ref)), mode="valid"), 0.0))
        corr = correlate(trial, ref, mode="valid") / np.maximum(denom, 1e-30)
        corr[denom < norm ** 2 * 1e-5] = -1.0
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
            band = (frequency >= 6.0) & (frequency <= 12.0)
            effective = float(np.dot(frequency[band], power[band]) / power[band].sum())
            chi[shot, receiver] = 2.0 * effective * abs(lag[shot, receiver])
    result = {}
    for name, selected in (("ultralong", data["offset_m"] >= 2805.0), ("3", data["offset_m"] >= crossover)):
        refs = reference & selected
        matched = refs & np.isfinite(chi)
        n = int(refs.sum())
        amplitudes = ratio[refs & np.isfinite(ratio)]
        fixed_amplitudes = fixed_ratio[refs & np.isfinite(fixed_ratio)]
        result[name] = dict(
            reference=n,
            matched=int(matched.sum()),
            unresolved_fraction=float((n - int((matched & (chi < 1.0)).sum())) / n) if n else None,
            median_abs_lag_ms=float(np.median(np.abs(lag[matched])) * 1000.0) if matched.any() else None,
            median_signed_lag_ms=float(np.median(lag[matched]) * 1000.0) if matched.any() else None,
            median_early_window_rms_ratio=float(np.median(amplitudes)) if len(amplitudes) else None,
            median_fixed_first_window_rms_ratio=float(np.median(fixed_amplitudes)) if len(fixed_amplitudes) else None,
            within_15ms_fraction_of_references=float((matched & (np.abs(lag) < 0.015)).sum() / n) if n else None,
        )
    arrays = dict(
        local_first_lag_s=lag, local_first_score=score, local_first_chi=chi,
        local_first_ref_ok=reference, local_first_early_rms_ratio=ratio,
        local_first_fixed_window_rms_ratio=fixed_ratio,
    )
    return result, arrays


class D3ATrainer:
    """D3-A 质量自归一 WS-OT 深部背景拉升训练器（1688 m+ 均衡早至窗，平滑 575-650 m 掩码）。"""

    def __init__(self, vp: np.ndarray, data: dict, cfg: dict, obs: np.ndarray,
                 source: np.ndarray, batch: int, device: str):
        self.data, self.cfg, self.device = data, cfg, device
        self.model = s4.ScaledGrid(vp, data["rho"], cfg, np.ones((cfg["nz"], 1), np.float32), device)
        self.prop = s4.imaging.make_propagator(self.model, s4.imaging.make_survey(data, cfg, source), device, config=cfg)
        self.prop.record_velocity = False
        w_map = balanced_far_weights(data["offset_m"])
        mask = w_map > 0.0
        self.active_shots = np.flatnonzero(mask.any(axis=1))
        self.window = early_window(data, cfg, source)
        self.obs = torch.as_tensor(obs, device=device)
        self.batches = []
        for start in range(0, len(self.active_shots), batch):
            ids = self.active_shots[start:start + batch]
            window_t = torch.as_tensor(self.window[ids], device=device)
            target_t = (self.obs[ids] * window_t).contiguous()
            ext_w = torch.as_tensor(w_map[ids][mask[ids]], device=device, dtype=torch.float32)
            loss = GlobalWeightedWS(
                cfg["dt_s"],
                cache_observed=True,
                trace_mask=mask[ids],
                external_trace_weights=ext_w,
                **WS_D3A,
            )
            self.batches.append((ids, window_t, target_t, loss))
        self.processor = s4.imaging.GradProcessor(
            norm_grad=False, forw_illumination=True, bounded_illumination=True,
            illumination_power=0.5, illumination_floor=0.05, illumination_max_gain=5.0, illumination_span=5,
        )
        self.depth_weight = depth_weight_mask(data["z_m"], cfg["nx"], 637.5, 662.5)
        self.frozen = data["z_m"] < 650.0
        self.last_sinkhorn = {}

    def gradient(self):
        self.model.zero_grad(set_to_none=True)
        grad = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(grad)
        objective, residual, iterations = 0.0, 0.0, 0
        for ids, window_t, target_t, loss in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=24)
            self.model.vp.retain_grad()
            value = loss.forward(fields["p"] * window_t, target_t)
            if not torch.isfinite(value):
                raise RuntimeError("D3-A 质量自归一 WS-OT 失配非有限")
            value.backward()
            grad += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(value.detach())
            residual = max(residual, float(loss.last_residual or 0.0))
            iterations = max(iterations, int(loss.last_iterations or 0))
        if not torch.isfinite(grad).all():
            raise RuntimeError("D3-A 物理 Vp 梯度含非有限值")
        self.last_sinkhorn = dict(max_residual_s2=residual, max_iterations=iterations)
        return objective, grad.cpu().numpy(), energy.cpu().numpy()

    def update(self, optimizer, gradient: np.ndarray, energy: np.ndarray):
        before = self.model.get_model("vp").copy()
        # 严格链式法则：对基底增量 v(z,x) = v0(z,x) + w_depth(z)*dv4(x) 求横向精确梯度，
        # 再做横向有界照明补偿与单次横向平滑，避免深部底段弱反射旁瓣被逐格 Adam 放大撕裂第四层。
        grad_x = np.sum(self.depth_weight * gradient.astype(np.float64), axis=0)
        illum_x = np.sum(self.depth_weight * np.maximum(energy.astype(np.float64), 0.0), axis=0)
        illum_smooth = gaussian_filter(illum_x, sigma=5.0, mode="nearest")
        ref_illum = float(np.median(illum_smooth[illum_smooth > 0.0])) if np.any(illum_smooth > 0.0) else 1.0
        scale_x = np.clip((ref_illum / np.maximum(illum_smooth, 0.05 * ref_illum)) ** 0.5, 1.0 / 5.0, 5.0)
        grad_x_proc = gaussian_filter(grad_x * scale_x, sigma=6.0, mode="nearest").astype(np.float32)
        processed = np.zeros_like(gradient, dtype=np.float32)
        processed[~self.frozen] = grad_x_proc[None, :]
        self.model.u.grad = torch.as_tensor(processed, device=self.device, dtype=self.model.u.dtype)
        optimizer.step()
        self.model.forward()
        proposal = self.model.get_model("vp").copy()
        # 深度掩码必须作用在 Adam 之后的实际增量上，防止 Adam 尺度不变性抵消衰减系数。
        delta = (proposal - before) * self.depth_weight
        after = np.clip(before + delta, 1300.0, 3300.0)
        after[self.frozen] = before[self.frozen]
        with torch.no_grad():
            self.model.u.copy_(torch.as_tensor(after, device=self.device) - self.model.vp_start)
        self.model.forward()
        actual = self.model.get_model("vp").copy()
        np.testing.assert_array_equal(actual[self.frozen], before[self.frozen])
        if not np.isfinite(actual).all() or actual.min() < 1300.0 or actual.max() > 3300.0:
            raise RuntimeError("D3-A 速度更新非有限或越界")
        return actual, processed


class D3BTrainer:
    """D3-B 全偏移四段均衡 L2 + TV 全深度精修训练器。"""

    def __init__(self, vp: np.ndarray, data: dict, cfg: dict, obs: np.ndarray,
                 source: np.ndarray, batch: int, device: str):
        self.data, self.cfg, self.device = data, cfg, device
        self.model = s4.ScaledGrid(vp, data["rho"], cfg, np.ones((cfg["nz"], 1), np.float32), device)
        self.prop = s4.imaging.make_propagator(self.model, s4.imaging.make_survey(data, cfg, source), device, config=cfg)
        self.prop.record_velocity = False
        self.obs = torch.as_tensor(obs, device=device)
        self.weight = torch.as_tensor(balanced_l2_weights(obs, data, cfg), device=device)
        self.batches = [np.arange(i, min(i + batch, len(obs))) for i in range(0, len(obs), batch)]

    def data_gradient(self):
        self.model.zero_grad(set_to_none=True)
        grad = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(grad)
        objective = 0.0
        dt = self.cfg["dt_s"]
        for ids in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=24)
            self.model.vp.retain_grad()
            diff_sq = (fields["p"] - self.obs[ids]).square()
            value = 0.5 * dt * (diff_sq * self.weight[ids, None, :]).sum()
            if not torch.isfinite(value):
                raise RuntimeError("D3-B 均衡 L2 失配非有限")
            value.backward()
            grad += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(value.detach())
        return grad, energy, objective

    def calibrate_tv(self) -> float:
        gd, _, _ = self.data_gradient()
        mask = (self.data["z_m"][:, None] >= 425.0) & s4.region_masks(self.data)["core"]
        q = self.model.vp.detach().clone().requires_grad_()
        gt, = torch.autograd.grad(s4.tv_value(q, self.cfg), q)
        d_sq = float(gd[mask].double().square().sum())
        t_sq = float(gt[mask].double().square().sum())
        if min(d_sq, t_sq) <= 0.0 or not math.isfinite(d_sq + t_sq):
            raise RuntimeError("D3-B 深部 TV 标定退化")
        return 0.0125 * math.sqrt(d_sq / t_sq)

    def step(self, optimizer, tv_coeff: float):
        before = self.model.get_model("vp").copy()
        gd, energy, data_val = self.data_gradient()
        self.model.forward()
        self.model.vp.retain_grad()
        tv = tv_coeff * s4.tv_value(self.model.vp, self.cfg)
        tv.backward()
        gt = self.model.vp.grad.detach()
        gtotal = gd + gt
        self.model.vp.grad = gtotal
        self.model.u.grad = gtotal.clone()
        optimizer.step()
        self.model.forward()
        after = np.clip(self.model.get_model("vp").copy(), 1300.0, 3300.0)
        with torch.no_grad():
            self.model.u.copy_(torch.as_tensor(after, device=self.device) - self.model.vp_start)
        self.model.forward()
        actual = self.model.get_model("vp").copy()
        return actual, data_val, float(tv.detach()), gd.cpu().numpy(), energy.cpu().numpy()


def evaluate_model(stage_dir: Path, step: int, vp: np.ndarray, data: dict, cfg: dict,
                   obs: np.ndarray, source: np.ndarray, device: str, syn: np.ndarray = None):
    if syn is None:
        s4.BATCH = BATCH
        syn, _ = s4.propagated(vp, data, cfg, source, device)
    audit, arrays = s4.wave_qc(obs, syn, data, cfg, source, 12)
    local, local_arrays = local_first_qc(obs, syn, data, cfg, source)
    metrics = s4.model_metrics(vp, data, s4.region_masks(data))
    error = vp - data["vp_true"]
    deep = np.broadcast_to((data["z_m"] >= 650.0)[:, None], vp.shape)
    deep_regions = {}
    for name, mask in s4.region_masks(data).items():
        sel = mask & deep
        if sel.any():
            deep_regions[name] = dict(rmse_m_s=s4.small.rms(error[sel]), bias_m_s=float(error[sel].mean()))
    record = dict(update=step, model=metrics, deep_regions=deep_regions, wave_qc_audit=audit, local_first=local)
    save_json(stage_dir / f"qc_{step:03d}.json", record)
    save_npz(stage_dir / f"model_{step:03d}.npz", vp=vp, **arrays, **local_arrays)
    print(
        f"[{stage_dir.name}] QC {step:03d} | L3_rmse={metrics['regions']['core_425_650']['rmse_m_s']:.1f} "
        f"L4_rmse={metrics['regions']['core_650_800']['rmse_m_s']:.1f} "
        f"L4_bias={metrics['regions']['core_650_800']['bias_m_s']:+.1f} "
        f"jump650={metrics['interfaces']['650']['jump_m_s']:+.1f} | "
        f"local_lag={local['ultralong']['median_abs_lag_ms']:.1f}ms "
        f"local_unres={local['ultralong']['unresolved_fraction']*100:.1f}% "
        f"base_unres={audit['basement']['all']['unresolved_fraction']*100:.1f}%",
        flush=True,
    )
    return record


def plot_history(stage_dir: Path, records: list):
    xs = [r["update"] for r in records]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    series = [
        ([r["model"]["regions"]["core_425_650"]["rmse_m_s"] for r in records], "425-650 m core RMSE (m/s)"),
        ([r["model"]["regions"]["core_650_800"]["rmse_m_s"] for r in records], "650-800 m core RMSE (m/s)"),
        ([r["model"]["interfaces"]["650"]["jump_m_s"] for r in records], "650 m interface jump (m/s)"),
        ([r["local_first"]["ultralong"]["median_abs_lag_ms"] for r in records], "Local first median |lag| (ms)"),
        ([r["local_first"]["ultralong"]["unresolved_fraction"] for r in records], "Local first unresolved frac"),
        ([r["wave_qc_audit"]["basement"]["all"]["unresolved_fraction"] for r in records], "Basement refl unresolved frac"),
    ]
    for ax, (ys, title) in zip(axes.flat, series):
        ax.plot(xs, ys, "o-")
        ax.set(title=title, xlabel="Update")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(stage_dir / "deep_recovery_history.png", dpi=160)
    plt.close(fig)


def plot_velocity(out_path: Path, vp_start: np.ndarray, vp_final: np.ndarray, vp_true: np.ndarray):
    fig, axes = plt.subplots(2, 2, figsize=(14, 6), constrained_layout=True)
    im0 = axes[0, 0].imshow(vp_start, extent=(0, 4800, 800, 0), vmin=1300, vmax=3300)
    axes[0, 0].set_title("Start (Stage 2a WS-dUOT)")
    axes[0, 1].imshow(vp_final, extent=(0, 4800, 800, 0), vmin=1300, vmax=3300)
    axes[0, 1].set_title("Final (D3 Relay)")
    lim = max(float(np.abs(vp_start - vp_true).max()), float(np.abs(vp_final - vp_true).max()))
    im1 = axes[1, 0].imshow(vp_start - vp_true, extent=(0, 4800, 800, 0), vmin=-lim, vmax=lim, cmap="RdBu_r")
    axes[1, 0].set_title("Start Vp - True (m/s)")
    axes[1, 1].imshow(vp_final - vp_true, extent=(0, 4800, 800, 0), vmin=-lim, vmax=lim, cmap="RdBu_r")
    axes[1, 1].set_title("Final Vp - True (m/s)")
    for ax in axes[1, :]:
        ax.set_xlabel("Distance (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)")
    fig.colorbar(im0, ax=axes[0, :], label="Vp (m/s)")
    fig.colorbar(im1, ax=axes[1, :], label="Vp error (m/s)")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def preflight(root: Path, source_dir: Path, device: str):
    """三项上线前体检：normalize_mass 中心差分梯度验证 + BATCH 2 vs 8 等价性 + 显存与深部梯度方向检查。"""
    root.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    torch.manual_seed(s4.small.SEED)
    data, cfg, obs, source = s4.band_inputs(source_dir, False, 12, False)
    vp_start = np.load(source_dir / "stage2a/cnn_ws_duot/final.npz")["vp"].astype(np.float32)

    # 1. Finite-difference directional derivative check on 2 edge shots
    fd_ids = np.array([0, 47])
    fd_data = s4.select_shots(data, fd_ids)
    fd_trainer = D3ATrainer(vp_start, fd_data, cfg, obs[fd_ids], source, batch=2, device=device)
    _, raw_g, _ = fd_trainer.gradient()
    direction = raw_g / max(float(np.abs(raw_g).max()), 1e-30)
    ad_dir = float(np.sum(raw_g.astype(np.float64) * direction.astype(np.float64)))

    def eval_obj(vp_trial: np.ndarray) -> float:
        s4.BATCH = 2
        p_np, _ = s4.propagated(vp_trial, fd_data, cfg, source, device)
        total = 0.0
        with torch.no_grad():
            for ids, window_t, target_t, loss in fd_trainer.batches:
                p_t = torch.as_tensor(p_np[ids], device=device)
                total += float(loss.forward(p_t * window_t, target_t))
        return total

    eps = 0.5
    fd_dir = (eval_obj((vp_start + eps * direction).astype(np.float32))
              - eval_obj((vp_start - eps * direction).astype(np.float32))) / (2.0 * eps)
    fd_rel = abs(ad_dir - fd_dir) / max(abs(ad_dir), 1e-30)
    del fd_trainer
    torch.cuda.empty_cache()

    # 2. BATCH=2 vs 8 equivalence & peak VRAM on 8 shots (edge + middle)
    eq_ids = np.array([0, 2, 16, 23, 24, 31, 45, 47])
    eq_data = s4.select_shots(data, eq_ids)
    eq_records = []
    eq_grads = []
    for batch in (2, BATCH):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        tr = D3ATrainer(vp_start, eq_data, cfg, obs[eq_ids], source, batch=batch, device=device)
        torch.cuda.synchronize(device)
        t0 = time.monotonic()
        val_cold, g_cold, energy = tr.gradient()
        torch.cuda.synchronize(device)
        cold_s = time.monotonic() - t0
        t0 = time.monotonic()
        val_warm, g_warm, _ = tr.gradient()
        torch.cuda.synchronize(device)
        warm_s = time.monotonic() - t0
        rec = dict(
            batch=batch, cold_objective=val_cold, warm_objective=val_warm,
            cold_seconds=cold_s, warm_seconds=warm_s,
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
            sinkhorn=tr.last_sinkhorn,
        )
        if batch == BATCH:
            opt = torch.optim.Adam(tr.model.parameters(), lr=D3A_LR_START, eps=ADAM_EPS)
            updated, proc_g = tr.update(opt, g_cold, energy)
            rec["frozen_max_change_m_s"] = float(np.abs(updated[tr.frozen] - vp_start[tr.frozen]).max())
            rec["actual_update_rms_m_s"] = s4.small.rms(updated - vp_start)
            z = eq_data["z_m"]
            core = (eq_data["x_m"] >= 1600.0) & (eq_data["x_m"] < 3200.0)
            m_650_800 = (z >= 650.0)[:, None] & core
            rec["core_650_800_up_frac"] = float((proc_g[m_650_800] < 0.0).mean())
            rec["core_650_800_mean_dv_m_s"] = float((updated - vp_start)[m_650_800].mean())
            rec["core_650_800_min_dv_m_s"] = float((updated - vp_start)[m_650_800].min())
            del opt
        eq_records.append(rec)
        eq_grads.append(g_cold)
        del tr

    obj_rel = abs(eq_records[1]["cold_objective"] - eq_records[0]["cold_objective"]) / max(abs(eq_records[0]["cold_objective"]), 1e-30)
    grad_rel = float(np.linalg.norm((eq_grads[1] - eq_grads[0]).astype(np.float64)) / max(np.linalg.norm(eq_grads[0].astype(np.float64)), 1e-30))
    total_mem = torch.cuda.get_device_properties(device).total_memory
    passed = bool(
        fd_rel <= 0.01
        and obj_rel < 1e-3
        and grad_rel < 1e-3
        and eq_records[1]["peak_reserved_bytes"] < 0.8 * total_mem
        and eq_records[1]["frozen_max_change_m_s"] == 0.0
        and eq_records[1]["core_650_800_up_frac"] > 0.80
        and eq_records[1]["core_650_800_mean_dv_m_s"] > 5.0
    )
    report = dict(
        passed=passed,
        created_utc=now(),
        source_dir=str(source_dir),
        device=device,
        finite_difference=dict(autodiff=ad_dir, finite_difference=fd_dir, relative_error=fd_rel),
        batch_equivalence=dict(objective_relative_diff=obj_rel, gradient_relative_l2=grad_rel, records=eq_records),
        estimated_full_d3a_iter_seconds=eq_records[1]["warm_seconds"] * math.ceil(48 / BATCH),
    )
    save_json(root / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("Preflight 体检未通过，详情见 preflight.json")


def run_relay(root: Path, source_dir: Path, device: str):
    """运行 D3-A（含早停与成功门控），达标后自动衔接 D3-B 全偏移均衡精修。"""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_status(root, "initializing", phase="init", source_dir=str(source_dir), device=device)
        pf_path = root / "preflight.json"
        if not pf_path.exists() or not json.loads(pf_path.read_text(encoding="utf-8")).get("passed"):
            raise RuntimeError("缺少通过的 preflight.json，禁止直接运行")

        torch.cuda.set_device(device)
        torch.manual_seed(s4.small.SEED)
        np.random.seed(s4.small.SEED)
        data, cfg, obs, source = s4.band_inputs(source_dir, False, 12, False)
        with np.load(source_dir / "stage2a/cnn_ws_duot/final.npz") as arc:
            vp_start = arc["vp"].astype(np.float32).copy()
            syn_start = arc["p_syn"]

        # ---------- Phase D3-A ----------
        d3a_dir = root / "d3a"
        d3a_dir.mkdir(parents=True, exist_ok=True)
        d3a_records = [evaluate_model(d3a_dir, 0, vp_start, data, cfg, obs, source, device, syn=syn_start)]
        plot_history(d3a_dir, d3a_records)
        start_l3_rmse = d3a_records[0]["model"]["regions"]["core_425_650"]["rmse_m_s"]

        trainer_a = D3ATrainer(vp_start, data, cfg, obs, source, batch=BATCH, device=device)
        opt_a = torch.optim.Adam(trainer_a.model.parameters(), lr=D3A_LR_START, eps=ADAM_EPS)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=D3A_UPDATES - 1, eta_min=D3A_LR_END)
        d3a_history = []
        vp = vp_start.copy()
        d3a_stop_reason = "completed_budget"
        write_status(root, "running", phase="d3a", update=0, total_updates=D3A_UPDATES, batch=BATCH, device=device)
        print(f"FORMAL_D3A_STARTED: normalize_mass=True, >=1688m bal, coherent_650_800_post_adam_mask, max_updates={D3A_UPDATES}", flush=True)

        deep_mask = np.broadcast_to((data["z_m"] >= 650.0)[:, None], vp.shape)
        masks = s4.region_masks(data)
        for step in range(1, D3A_UPDATES + 1):
            t0 = time.monotonic()
            val, grad, energy = trainer_a.gradient()
            lr_now = opt_a.param_groups[0]["lr"]
            before = trainer_a.model.get_model("vp").copy()
            vp, proc = trainer_a.update(opt_a, grad, energy)
            sched_a.step()
            torch.cuda.synchronize(device)
            dt_s = time.monotonic() - t0
            mstats = s4.model_metrics(vp, data, masks)
            rec = dict(
                update=step, loss=val, lr_m_s=lr_now, seconds=dt_s,
                model=mstats,
                deep_gradient_norm_fraction=float(np.linalg.norm(grad[deep_mask]) / max(np.linalg.norm(grad), 1e-30)),
                delta_vp_rms_m_s=s4.small.rms(vp - before),
                sinkhorn=trainer_a.last_sinkhorn,
            )
            d3a_history.append(rec)
            tmp = d3a_dir / "checkpoint.pt.tmp"
            torch.save(dict(update=step, vp=vp, model=trainer_a.model.state_dict(),
                            optimizer=opt_a.state_dict(), scheduler=sched_a.state_dict(), history=d3a_history), tmp)
            tmp.replace(d3a_dir / "checkpoint.pt")
            save_json(d3a_dir / "history.json", dict(updates=d3a_history))
            save_npz(d3a_dir / "last_gradients.npz", g_data=grad, g_processed=proc, illumination=energy, delta_vp=vp - before)
            print(
                f"[d3a] UPDATE {step}/{D3A_UPDATES} loss={val:.6e} lr={lr_now:.2f} "
                f"L3_rmse={mstats['regions']['core_425_650']['rmse_m_s']:.1f} "
                f"L4_rmse={mstats['regions']['core_650_800']['rmse_m_s']:.1f} "
                f"L4_bias={mstats['regions']['core_650_800']['bias_m_s']:+.1f} "
                f"jump650={mstats['interfaces']['650']['jump_m_s']:+.1f} dt={dt_s:.1f}s",
                flush=True,
            )
            write_status(root, "running", phase="d3a", update=step, total_updates=D3A_UPDATES,
                         last_seconds=dt_s, loss=val, L4_rmse=mstats["regions"]["core_650_800"]["rmse_m_s"])

            if step % 5 == 0 or step == D3A_UPDATES:
                qc_rec = evaluate_model(d3a_dir, step, vp, data, cfg, obs, source, device)
                d3a_records.append(qc_rec)
                save_json(d3a_dir / "qc_history.json", dict(records=d3a_records))
                plot_history(d3a_dir, d3a_records)
                plot_velocity(d3a_dir / "velocity_comparison.png", vp_start, vp, data["vp_true"])

                # 1. 提前达标退出
                loc = qc_rec["local_first"]["ultralong"]
                l4 = qc_rec["model"]["regions"]["core_650_800"]
                j650 = qc_rec["model"]["interfaces"]["650"]["jump_m_s"]
                if (loc["median_abs_lag_ms"] is not None and loc["median_abs_lag_ms"] < 15.0
                        and loc["unresolved_fraction"] is not None and loc["unresolved_fraction"] <= 0.15
                        and j650 > 150.0 and abs(l4["bias_m_s"]) < 150.0):
                    d3a_stop_reason = "early_exit_passed_all_criteria"
                    print(f"[d3a] 第 {step} 轮提前全部达标，转入 D3-B 精修。", flush=True)
                    break

                # 2. 第三层保护护栏
                if qc_rec["model"]["regions"]["core_425_650"]["rmse_m_s"] > start_l3_rmse + 40.0:
                    d3a_stop_reason = "layer3_degradation_guardrail"
                    print(f"[d3a] 第 {step} 轮触发第三层保护护栏，提前停机。", flush=True)
                    break

                # 3. 运动学停滞护栏（25 轮后连续 15 轮无改善）
                if step >= 25 and len(d3a_records) >= 4:
                    prev = d3a_records[-4]  # 15 updates earlier
                    lag_prev = prev["local_first"]["ultralong"]["median_abs_lag_ms"]
                    lag_now = loc["median_abs_lag_ms"]
                    rmse_prev = prev["model"]["regions"]["core_650_800"]["rmse_m_s"]
                    rmse_now = l4["rmse_m_s"]
                    if (lag_prev is not None and lag_now is not None
                            and (lag_prev - lag_now) < 3.0 and (rmse_prev - rmse_now) < 15.0):
                        d3a_stop_reason = "kinematic_stagnation_guardrail"
                        print(f"[d3a] 第 {step} 轮触发运动学停滞护栏（15 轮内时差改善 <3 ms 且深部 RMSE 改善 <15 m/s）。", flush=True)
                        break

        save_npz(d3a_dir / "final.npz", vp=vp)
        d3a_final = d3a_records[-1]
        d3a_loc = d3a_final["local_first"]["ultralong"]
        d3a_l4 = d3a_final["model"]["regions"]["core_650_800"]
        d3a_j650 = d3a_final["model"]["interfaces"]["650"]["jump_m_s"]
        d3b_gate = dict(
            local_lag_lt_25ms=d3a_loc["median_abs_lag_ms"] is not None and d3a_loc["median_abs_lag_ms"] < 25.0,
            jump650_gt_100=d3a_j650 > 100.0,
            deep_abs_bias_lt_250=abs(d3a_l4["bias_m_s"]) < 250.0,
        )
        d3b_eligible = all(d3b_gate.values())
        del trainer_a, opt_a, sched_a
        torch.cuda.empty_cache()

        # ---------- Phase D3-B (Gated) ----------
        d3b_final = None
        d3b_tv_coeff = None
        if d3b_eligible:
            d3b_dir = root / "d3b"
            d3b_dir.mkdir(parents=True, exist_ok=True)
            d3b_records = [evaluate_model(d3b_dir, 0, vp, data, cfg, obs, source, device)]
            plot_history(d3b_dir, d3b_records)
            trainer_b = D3BTrainer(vp, data, cfg, obs, source, batch=BATCH, device=device)
            d3b_tv_coeff = trainer_b.calibrate_tv()
            save_json(d3b_dir / "tv_calibration.json", dict(coefficient=d3b_tv_coeff, target_ratio=0.0125))
            opt_b = torch.optim.Adam(trainer_b.model.parameters(), lr=D3B_LR_START, eps=ADAM_EPS)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=D3B_UPDATES - 1, eta_min=D3B_LR_END)
            d3b_history = []
            write_status(root, "running", phase="d3b", update=0, total_updates=D3B_UPDATES, batch=BATCH, device=device)
            print(f"FORMAL_D3B_STARTED: 4-bin balanced L2 + TV(coeff={d3b_tv_coeff:.4g}), updates={D3B_UPDATES}", flush=True)
            for step in range(1, D3B_UPDATES + 1):
                t0 = time.monotonic()
                lr_now = opt_b.param_groups[0]["lr"]
                vp, dval, tval, g_np, e_np = trainer_b.step(opt_b, d3b_tv_coeff)
                sched_b.step()
                torch.cuda.synchronize(device)
                dt_s = time.monotonic() - t0
                mstats = s4.model_metrics(vp, data, masks)
                d3b_history.append(dict(update=step, loss_data=dval, loss_tv=tval, lr_m_s=lr_now, seconds=dt_s, model=mstats))
                save_json(d3b_dir / "history.json", dict(updates=d3b_history))
                tmp = d3b_dir / "checkpoint.pt.tmp"
                torch.save(dict(update=step, vp=vp, model=trainer_b.model.state_dict(),
                                optimizer=opt_b.state_dict(), scheduler=sched_b.state_dict(), history=d3b_history), tmp)
                tmp.replace(d3b_dir / "checkpoint.pt")
                print(
                    f"[d3b] UPDATE {step}/{D3B_UPDATES} data={dval:.6e} tv={tval:.4g} lr={lr_now:.2f} "
                    f"L3_rmse={mstats['regions']['core_425_650']['rmse_m_s']:.1f} "
                    f"L4_rmse={mstats['regions']['core_650_800']['rmse_m_s']:.1f} "
                    f"jump650={mstats['interfaces']['650']['jump_m_s']:+.1f} dt={dt_s:.1f}s",
                    flush=True,
                )
                write_status(root, "running", phase="d3b", update=step, total_updates=D3B_UPDATES, last_seconds=dt_s)
                if step % 5 == 0 or step == D3B_UPDATES:
                    qc_rec = evaluate_model(d3b_dir, step, vp, data, cfg, obs, source, device)
                    d3b_records.append(qc_rec)
                    save_json(d3b_dir / "qc_history.json", dict(records=d3b_records))
                    plot_history(d3b_dir, d3b_records)
                    plot_velocity(d3b_dir / "velocity_comparison.png", vp_start, vp, data["vp_true"])
            save_npz(d3b_dir / "final.npz", vp=vp)
            d3b_final = d3b_records[-1]

        final_rec = d3b_final if d3b_final is not None else d3a_final
        plot_velocity(root / "velocity_comparison.png", vp_start, vp, data["vp_true"])
        save_npz(root / "final.npz", vp=vp)
        assessment = dict(
            completed_utc=now(),
            d3a_stop_reason=d3a_stop_reason,
            d3b_gate=d3b_gate,
            d3b_executed=d3b_eligible,
            d3b_tv_coefficient=d3b_tv_coeff,
            initial=d3a_records[0],
            d3a_final=d3a_final,
            d3b_final=d3b_final,
            final=final_rec,
        )
        save_json(root / "assessment.json", assessment)
        write_status(root, "completed", phase="done", d3a_stop_reason=d3a_stop_reason, d3b_executed=d3b_eligible)
        print(f"RELAY_COMPLETED: d3a_stop={d3a_stop_reason}, d3b_executed={d3b_eligible}", flush=True)


def pick_gpu(requested: str) -> dict:
    inventory = s4.gpu_inventory()
    if requested != "auto":
        idx = int(requested.split(":")[1])
        gpu = next(g for g in inventory if g["index"] == idx)
        if gpu["busy"] or gpu["util"] > 10 or gpu["free_mib"] < 16384:
            raise RuntimeError(f"指定 GPU {requested} 当前不可用: {gpu}")
        return gpu
    # 优先选空闲显存最多的 GPU
    candidates = [g for g in inventory if not g["busy"] and g["util"] <= 10 and g["free_mib"] >= 16384]
    if not candidates:
        raise RuntimeError(f"当前无空闲 GPU: {inventory}")
    return max(candidates, key=lambda g: g["free_mib"])


def submit(root: Path, source_dir: Path, requested_device: str):
    """以 nohup + start_new_session 提交独立后台反演进程，返回 PID 供核验。"""
    if (root / "submission.json").exists():
        raise RuntimeError(f"该目录已提交任务: {root}")
    pf_path = root / "preflight.json"
    if not pf_path.exists() or not json.loads(pf_path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("请先运行 preflight 并确保通过")
    gpu = pick_gpu(requested_device)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu["uuid"],
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        PYTHONUTF8="1",
    )
    cmd = [
        "nohup", sys.executable, "-u", str(Path(__file__).resolve()),
        "run", "--root", str(root), "--source", str(source_dir), "--device", "cuda:0",
    ]
    with (root / "run.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    meta = dict(
        pid=proc.pid,
        sid=os.getsid(proc.pid),
        submitted_utc=now(),
        physical_gpu=gpu["index"],
        gpu=gpu,
        root=str(root),
        source_dir=str(source_dir),
        python=sys.executable,
        batch=BATCH,
        d3a_max_updates=D3A_UPDATES,
        d3b_updates=D3B_UPDATES,
    )
    save_json(root / "submission.json", meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "submit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.root.resolve()
    source_dir = args.source.resolve()
    try:
        if args.action == "preflight":
            dev = "cuda:1" if args.device == "auto" else args.device
            preflight(root, source_dir, dev)
        elif args.action == "run":
            dev = "cuda:0" if args.device == "auto" else args.device
            run_relay(root, source_dir, dev)
        elif args.action == "submit":
            submit(root, source_dir, args.device)
    except Exception:
        if args.action == "run":
            write_status(root, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

