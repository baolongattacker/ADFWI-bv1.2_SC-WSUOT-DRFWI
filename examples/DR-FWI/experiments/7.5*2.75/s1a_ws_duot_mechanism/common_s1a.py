"""S1a（Deepwave 主线）WS-dUOT 机理消融、数值精度与优化诊断公共模块。"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, find_peaks, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[4]
DR_FWI_ROOT = REPO_ROOT / "examples" / "DR-FWI"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DR_FWI_ROOT) not in sys.path:
    sys.path.insert(0, str(DR_FWI_ROOT))

from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from workflow.data_io import cosine_record_taper, sha256
from workflow.model_loss import peak_normalized_l2, resolve_ws_params

DT_S = 0.001
NT = 5501
RECORD_TAPER_S = 0.25
HYBRID_LAMBDA_PRIMARY = 0.35
HYBRID_LAMBDAS = (0.17, 0.35, 0.86)

FROZEN_ROOT = DR_FWI_ROOT / "experiments" / "a100_multiscale_v4_dw" / "frozen"
BAND_8P5_PATH = FROZEN_ROOT / "bands" / "band_8p5.npz"
BAND_15_PATH = FROZEN_ROOT / "bands" / "band_15.npz"
MODELS_GEOM_PATH = FROZEN_ROOT / "models_and_geometry.npz"
HOLDOUT_PRED_PATH = (
    DR_FWI_ROOT
    / "experiments"
    / "s0_gpu_acceptance_20261214"
    / "ablation_3step"
    / "runs"
    / "b_grid_ws"
    / "report"
    / "holdout_prediction.npz"
)


def collect_provenance() -> dict:
    """采集源码指纹、Git HEAD、冻结算例配置及运行环境元数据。"""
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()
    git_short = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()
    tracked_files = {
        "ADFWI/fwi/misfit/ws_duot.py": sha256(REPO_ROOT / "ADFWI/fwi/misfit/ws_duot.py"),
        "examples/DR-FWI/workflow/model_loss.py": sha256(
            REPO_ROOT / "examples/DR-FWI/workflow/model_loss.py"
        ),
        "examples/DR-FWI/marmousi_working_window_common.py": sha256(
            REPO_ROOT / "examples/DR-FWI/marmousi_working_window_common.py"
        ),
        "band_8p5.npz": sha256(BAND_8P5_PATH),
        "band_15.npz": sha256(BAND_15_PATH),
        "models_and_geometry.npz": sha256(MODELS_GEOM_PATH),
        "holdout_prediction.npz": sha256(HOLDOUT_PRED_PATH),
    }
    params_8p5 = resolve_ws_params(DT_S, NT, [2.5, 8.5])
    params_15 = resolve_ws_params(DT_S, NT, [2.5, 15.0])
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "git_head": git_head,
        "git_short": git_short,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": gpu_name,
        "numpy": np.__version__,
        "sha256": tracked_files,
        "resolved_ws_params_band_8p5": {
            k: list(v) if isinstance(v, tuple) else v for k, v in params_8p5.items()
        },
        "resolved_ws_params_band_15": {
            k: list(v) if isinstance(v, tuple) else v for k, v in params_15.items()
        },
    }


def load_frozen_wavelet(
    band: str = "8p5",
    *,
    center_t_s: float = 2.5,
    dt_s: float = DT_S,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """读取冻结主震子波并利用傅里叶相移中心化至 center_t_s，同时返回频谱统计。"""
    path = BAND_8P5_PATH if band == "8p5" else BAND_15_PATH
    with np.load(path) as zf:
        raw = np.asarray(zf["wavelet"], dtype=np.float64)
    nt = int(raw.shape[0])
    peak_idx = int(np.argmax(np.abs(raw)))
    orig_peak_t = peak_idx * dt_s
    taper = torch.as_tensor(
        cosine_record_taper(nt, dt_s, RECORD_TAPER_S), device=device, dtype=dtype
    )
    base_raw = torch.as_tensor(raw, device=device, dtype=dtype)
    centered = shift_trace(base_raw, center_t_s - orig_peak_t, dt=dt_s) * taper
    # 能量归一化（峰值按自身幅值记录，保留物理/相对幅值信息）
    spec = np.abs(np.fft.rfft(centered.detach().cpu().numpy().astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(nt, d=dt_s)
    pos = freqs > 0.0
    power = spec[pos]
    f_pos = freqs[pos]
    total_power = float(power.sum())
    f_peak = float(f_pos[int(np.argmax(power))])
    f_centroid = float(np.sum(f_pos * power) / total_power)
    e_2p5_3p5 = float(power[(f_pos >= 2.5) & (f_pos <= 3.5)].sum() / total_power)
    e_2p5_4p0 = float(power[(f_pos >= 2.5) & (f_pos <= 4.0)].sum() / total_power)
    stats = {
        "band": band,
        "nt": nt,
        "dt_s": dt_s,
        "orig_peak_t_s": orig_peak_t,
        "center_t_s": center_t_s,
        "peak_amp": float(centered.abs().max().item()),
        "f_peak_hz": f_peak,
        "f_centroid_hz": f_centroid,
        "T_peak_s": 1.0 / f_peak,
        "T_centroid_s": 1.0 / f_centroid,
        "energy_frac_2p5_3p5": e_2p5_3p5,
        "energy_frac_2p5_4p0": e_2p5_4p0,
    }
    return centered, taper, stats


def make_bandlimited_pulse(
    low_hz: float,
    high_hz: float,
    *,
    nt: int = NT,
    dt_s: float = DT_S,
    center_t_s: float = 2.5,
    ricker_f0_hz: float = 6.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """构造零相位带限 Ricker 子波，用于 2.5–3.5 Hz 纯低频对照。"""
    t = (np.arange(nt, dtype=np.float64) * dt_s) - center_t_s
    a = (math.pi * ricker_f0_hz * t) ** 2
    ricker = (1.0 - 2.0 * a) * np.exp(-a)
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=1.0 / dt_s, output="sos")
    bp = sosfiltfilt(sos, ricker)
    bp = bp / max(float(np.max(np.abs(bp))), 1e-12)
    taper = cosine_record_taper(nt, dt_s, RECORD_TAPER_S)
    return torch.as_tensor((bp * taper).astype(np.float64), device=device, dtype=dtype)


def shift_trace(
    base_wavelet: torch.Tensor,
    shift_s: torch.Tensor | float,
    *,
    dt: float = DT_S,
) -> torch.Tensor:
    """可微傅里叶时移：支持对 shift_s 求精确解析 autograd 导数。"""
    nt = base_wavelet.shape[-1]
    shift_t = (
        shift_s
        if isinstance(shift_s, torch.Tensor)
        else torch.as_tensor(shift_s, device=base_wavelet.device, dtype=base_wavelet.dtype)
    )
    freqs = torch.fft.rfftfreq(nt, d=dt, device=base_wavelet.device, dtype=base_wavelet.dtype)
    spec = torch.fft.rfft(base_wavelet)
    phase = -2.0 * math.pi * freqs * shift_t.unsqueeze(-1) if shift_t.ndim > 0 else -2.0 * math.pi * freqs * shift_t
    shifted_spec = spec * torch.exp(1j * phase)
    return torch.fft.irfft(shifted_spec, n=nt)


def make_canonical_ws(
    band: str | Sequence[float] = (2.5, 8.5),
    *,
    ws_overrides: Optional[dict] = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[Misfit_WS_dUOT, dict]:
    """按 Deepwave 工作流标准口径构造 Misfit_WS_dUOT。"""
    b_arg = [2.5, 8.5] if band == "8p5" else ([2.5, 15.0] if band == "15" else list(band))
    params = resolve_ws_params(DT_S, NT, b_arg, ws_config=ws_overrides)
    ws = Misfit_WS_dUOT(DT_S, **params).to(device=device, dtype=dtype)
    return ws, params


def _broadband_analytic_scattering(
    ws: Misfit_WS_dUOT,
    waveform: torch.Tensor,
    *,
    amplitude_floor: Optional[torch.Tensor | float] = None,
) -> torch.Tensor:
    """宽带 Hilbert 解析包络 + 与 M5 完全相同的 Charbonnier 模长、J 高斯平滑与 time_bin 分箱。

    返回形状 [炮×道, 1, 箱] 的无量纲散射质量（乘 obs_mass 归一化前）。
    """
    nshot, nt, nreceiver = waveform.shape
    traces = waveform.transpose(1, 2).reshape(nshot * nreceiver, nt)
    sigma_max = 1.0 / (2.0 * math.pi * min(ws.frequencies) / 4.0)
    pad = math.ceil(5.0 * sigma_max / ws.dt)
    nfft = 1 << (nt + 2 * pad - 1).bit_length()
    spectrum = torch.fft.rfft(F.pad(traces, (pad, pad)), n=nfft)
    # 严格对齐 ws_duot.py:346-350：零频与 Nyquist 置零，严格正频率乘 2
    analytic_spec = 2.0 * spectrum
    analytic_spec[:, 0] = 0.0
    analytic_spec[:, -1] = 0.0
    analytic_spec = F.pad(analytic_spec, (0, nfft - analytic_spec.shape[-1]))
    coeffs = torch.fft.ifft(analytic_spec)[..., pad : pad + nt]

    floor = ws.amplitude_floor if amplitude_floor is None else amplitude_floor
    modulus = (coeffs.real.square() + coeffs.imag.square() + floor ** 2).sqrt() - floor

    fwhm = (2 ** ws.J) * ws.dt
    gaussian_sigma = fwhm / math.sqrt(8.0 * math.log(2.0))
    radius = math.ceil(4.0 * gaussian_sigma / ws.dt)
    offsets = (
        torch.arange(-radius, radius + 1, device=traces.device, dtype=traces.dtype) * ws.dt
    )
    gaussian = torch.exp(-0.5 * (offsets / gaussian_sigma).square())
    gaussian = (gaussian / gaussian.sum()).reshape(1, 1, -1)
    scattering = F.conv1d(modulus.reshape(-1, 1, nt), gaussian, padding=radius).reshape(
        -1, 1, nt
    )
    pos_floor = floor if ws.mass_floor is None else ws.mass_floor
    if isinstance(pos_floor, torch.Tensor):
        scattering = torch.maximum(scattering, pos_floor)
    else:
        scattering = scattering.clamp_min(pos_floor)

    right_pad = (-nt) % ws.time_bin
    binned = F.pad(scattering, (0, right_pad))
    weights = binned.reshape(nshot * nreceiver, 1, -1, ws.time_bin).sum(-1) * ws.dt
    return weights


def _balanced_sinkhorn_ot(
    a: torch.Tensor,
    b: torch.Tensor,
    cost: torch.Tensor,
    epsilon: float,
    *,
    max_iter: int = 8192,
    marginal_tol: float = 1e-7,
    label: str = "M6b",
) -> torch.Tensor:
    """真平衡 log-Sinkhorn（rho -> inf, contraction=1），在 FP64 下求解并按包络定理反传。"""
    orig_dtype = a.dtype
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    cost64 = cost.to(torch.float64)
    scaled_cost = cost64 / epsilon

    with torch.no_grad():
        log_a_full = a64.log()
        log_b_full = b64.log()
        f_full = torch.zeros_like(a64)
        g_full = torch.zeros_like(b64)
        active = torch.arange(a64.shape[0], device=a64.device)
        a_act = a64
        b_act = b64
        la = log_a_full
        lb = log_b_full
        f = f_full
        g = g_full
        max_err = float("inf")
        for it in range(1, max_iter + 1):
            log_g = lb + g / epsilon
            f = -epsilon * torch.logsumexp(log_g[:, None, :] - scaled_cost, dim=2)
            log_f = la + f / epsilon
            g = -epsilon * torch.logsumexp(log_f[:, :, None] - scaled_cost, dim=1)
            if it % 16 == 0 or it == max_iter:
                # 半步再更新一次 f 减少 Gauss-Seidel 滞后并按行紧致剔除已收敛行
                f = -epsilon * torch.logsumexp((lb + g / epsilon)[:, None, :] - scaled_cost, dim=2)
                log_plan = (
                    (la + f / epsilon)[:, :, None]
                    + (lb + g / epsilon)[:, None, :]
                    - scaled_cost
                )
                plan = log_plan.exp()
                err_row = torch.maximum(
                    (plan.sum(dim=2) - a_act).abs().amax(dim=1),
                    (plan.sum(dim=1) - b_act).abs().amax(dim=1),
                )
                max_err = float(err_row.max())
                if not math.isfinite(max_err):
                    raise RuntimeError(f"{label} Sinkhorn 非有限边缘误差：{max_err}")
                done_mask = err_row <= marginal_tol
                if done_mask.any():
                    f_full[active[done_mask]] = f[done_mask]
                    g_full[active[done_mask]] = g[done_mask]
                if done_mask.all():
                    active = active[:0]
                    break
                if done_mask.any():
                    keep = ~done_mask
                    active = active[keep]
                    a_act = a_act[keep]
                    b_act = b_act[keep]
                    la = la[keep]
                    lb = lb[keep]
                    f = f[keep]
                    g = g[keep]
        if active.numel() > 0:
            raise RuntimeError(
                f"{label} 平衡 Sinkhorn 未收敛（iter={max_iter}, remain={active.numel()}, max_marginal_err={max_err:.3e} > {marginal_tol:.3e}）"
            )

    # 平衡 OT 的半对偶包络目标（含 epsilon * m_a * m_b）：
    # OT_eps(a,b) = <a, f> + <b, g> - eps * (<pi, 1> - m_a * m_b)
    log_plan = (
        (a64.log() + f_full / epsilon)[:, :, None]
        + (b64.log() + g_full / epsilon)[:, None, :]
        - scaled_cost
    )
    plan_mass = torch.logsumexp(log_plan.flatten(1), dim=1).exp()
    ot_val = (a64 * f_full).sum(dim=1) + (b64 * g_full).sum(dim=1) - epsilon * (
        plan_mass - a64.sum(dim=1) * b64.sum(dim=1)
    )
    return ot_val.to(orig_dtype)


class AblationLossSuite:
    """统一封装 S1a 全部对照与消融失配函数，保证同口径幅值、时间窗与通道归约。"""

    def __init__(
        self,
        band: str | Sequence[float] = (2.5, 8.5),
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        hybrid_lambda: float = HYBRID_LAMBDA_PRIMARY,
        chunk_size: int = 2048,
        bin10_chunk_size: int = 256,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.hybrid_lambda = float(hybrid_lambda)

        self.ws_m5, self.params_m5 = make_canonical_ws(
            band, ws_overrides={"chunk_size": int(chunk_size)}, device=self.device, dtype=self.dtype
        )
        self.ws_m3b_bin69, _ = make_canonical_ws(
            band,
            ws_overrides={"J": 0, "time_bin": 69, "chunk_size": int(chunk_size)},
            device=self.device,
            dtype=self.dtype,
        )
        self.ws_m3b_bin10, _ = make_canonical_ws(
            band,
            ws_overrides={"J": 0, "time_bin": 10, "chunk_size": int(bin10_chunk_size)},
            device=self.device,
            dtype=self.dtype,
        )
        self.ws_m6a, _ = make_canonical_ws(
            band,
            ws_overrides={"normalize_mass": True, "chunk_size": int(chunk_size)},
            device=self.device,
            dtype=self.dtype,
        )
        self.ws_m5_no_pre, _ = make_canonical_ws(
            band,
            ws_overrides={"pre_trace_normalize": False, "chunk_size": int(chunk_size)},
            device=self.device,
            dtype=self.dtype,
        )

    def _m5_features(self, syn: torch.Tensor, obs: torch.Tensor):
        nshot, nt, nrec = syn.shape
        obs_state = self.ws_m5._prepare_observed(obs)
        syn_in = syn / obs_state["safe_peak"] if obs_state["safe_peak"] is not None else syn
        a, times = self.ws_m5.scattering_weights(syn_in, amplitude_floor=obs_state["floor_tensor"])
        if obs_state["obs_mass"] is not None:
            a = (a / obs_state["obs_mass"]).clamp_min(1e-12)
        cost = 0.5 * (times[:, None] - times[None, :]).square()
        return a, obs_state["weights"], cost, nshot, nrec

    def trace_loss(self, method: str, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """输入 [炮, 时间, 道]，返回逐道损失 [炮, 道]。"""
        nshot, nt, nrec = syn.shape
        if method == "M1":
            peak = obs.abs().amax(dim=1, keepdim=True)
            safe_peak = torch.where(peak > 0, peak, torch.ones_like(peak))
            return 0.5 * DT_S * ((syn - obs) / safe_peak).square().sum(dim=1)

        if method == "M5":
            return self.ws_m5.trace_losses(syn, obs)

        if method == "M5_no_pre":
            return self.ws_m5_no_pre.trace_losses(syn, obs)

        if method == "M2":
            a, b, _, _, _ = self._m5_features(syn, obs)
            a_flat = a.flatten(0, 1)
            l2 = 0.5 * (a_flat - b).square().sum(dim=1)
            return l2.reshape(nshot, nrec, -1).mean(dim=2)

        if method == "M3a":
            peak = obs.abs().amax(dim=1, keepdim=True)
            safe_peak = torch.where(peak > 0, peak, torch.ones_like(peak))
            obs_in = obs / safe_peak
            syn_in = syn / safe_peak
            b_raw = _broadband_analytic_scattering(self.ws_m5, obs_in)
            obs_mass = b_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            b = (b_raw / obs_mass).clamp_min(1e-12).flatten(0, 1)
            a_raw = _broadband_analytic_scattering(self.ws_m5, syn_in)
            a = (a_raw / obs_mass).clamp_min(1e-12).flatten(0, 1)
            times = self.ws_m5._bin_times(nt, syn.device, syn.dtype)
            cost = 0.5 * (times[:, None] - times[None, :]).square()
            vals = self.ws_m5.divergence(a, b, cost)
            return vals.reshape(nshot, nrec, -1).mean(dim=2)

        if method == "M3b_bin69":
            return self.ws_m3b_bin69.trace_losses(syn, obs)

        if method == "M3b_bin10":
            return self.ws_m3b_bin10.trace_losses(syn, obs)

        if method == "M4":
            a, b, cost, _, _ = self._m5_features(syn, obs)
            a_flat = a.flatten(0, 1)
            vals = []
            for start in range(0, a_flat.shape[0], self.ws_m5.chunk_size):
                end = min(start + self.ws_m5.chunk_size, a_flat.shape[0])
                vals.append(
                    self.ws_m5._transport_cost(
                        a_flat[start:end], b[start:end], cost, f"M4_UOT_{start}_{end}"
                    )
                )
            return torch.cat(vals).reshape(nshot, nrec, -1).mean(dim=2)

        if method == "M6a":
            return self.ws_m6a.trace_losses(syn, obs)

        if method == "M6b":
            obs_state = self.ws_m6a._prepare_observed(obs)
            syn_in = syn / obs_state["safe_peak"] if obs_state["safe_peak"] is not None else syn
            a, times = self.ws_m6a.scattering_weights(syn_in, amplitude_floor=obs_state["floor_tensor"])
            a_flat = a.flatten(0, 1)
            b_flat = obs_state["weights"]
            cost = 0.5 * (times[:, None] - times[None, :]).square()
            vals = []
            for start in range(0, a_flat.shape[0], self.ws_m6a.chunk_size):
                end = min(start + self.ws_m6a.chunk_size, a_flat.shape[0])
                ac, bc = a_flat[start:end], b_flat[start:end]
                cross = _balanced_sinkhorn_ot(ac, bc, cost, self.ws_m6a.epsilon, label="M6b_cross")
                self_a = _balanced_sinkhorn_ot(ac, ac, cost, self.ws_m6a.epsilon, label="M6b_self_a")
                with torch.no_grad():
                    self_b = _balanced_sinkhorn_ot(bc, bc, cost, self.ws_m6a.epsilon, label="M6b_self_b")
                vals.append(cross - 0.5 * (self_a + self_b))
            return torch.cat(vals).reshape(nshot, nrec, -1).mean(dim=2)

        if method.startswith("M7"):
            lam = self.hybrid_lambda
            if "_" in method:
                lam = float(method.split("_", 1)[1])
            return self.trace_loss("M5", syn, obs) + lam * self.trace_loss("M1", syn, obs)

        raise ValueError(f"未知消融方法: {method!r}")


def build_perband_matched_ws(
    frequencies: Sequence[float] = (2.8, 4.8, 7.2),
    *,
    bin_dt_ref: float = 0.025,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[List[Misfit_WS_dUOT], List[dict]]:
    """为每个子带单独标定 (J_k, epsilon_k, rho_k, time_bin_k)，消除跨频带尺度排斥。"""
    instances, specs = [], []
    for f_k in frequencies:
        p = Misfit_WS_dUOT.calibrate_time_params(DT_S, NT, (f_k,), bin_dt_ref=bin_dt_ref)
        p.update(
            amplitude_floor=1e-3,
            mass_floor=1e-6,
            max_iter=512,
            tolerance=1e-5,
            chunk_size=128,
            cache_observed=False,
            pre_trace_normalize=True,
            trace_normalize=False,
        )
        ws = Misfit_WS_dUOT(DT_S, **p).to(device=device, dtype=dtype)
        instances.append(ws)
        specs.append({k: list(v) if isinstance(v, tuple) else v for k, v in p.items()})
    return instances, specs


def eval_perband_ws(instances: Sequence[Misfit_WS_dUOT], syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """等权平均多频带独立标定 WS-dUOT 实例的逐道失配。"""
    losses = [ws.trace_losses(syn, obs) for ws in instances]
    return torch.stack(losses, dim=0).mean(dim=0)


def analyze_1d_curve(
    shifts: np.ndarray,
    losses: np.ndarray,
    grads: np.ndarray,
    *,
    t0_period_s: float,
    prominence_rel: float = 1e-6,
) -> dict:
    """定量解析一维扫描失配曲线的全局极小、局部极小、单调吸引域与小位移曲率。"""
    shifts = np.asarray(shifts, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    grads = np.asarray(grads, dtype=np.float64)

    idx_min = int(np.argmin(losses))
    shift_min = float(shifts[idx_min])
    loss_min = float(losses[idx_min])
    span = max(float(np.max(losses) - np.min(losses)), 1e-30)

    # 局部极小值（原始与去抖动）
    raw_min_idx = [
        i
        for i in range(1, len(losses) - 1)
        if losses[i] < losses[i - 1] and losses[i] <= losses[i + 1]
    ]
    prom_idx, _ = find_peaks(-losses, prominence=max(prominence_rel * span, 1e-18))
    # 若端点严格最低也可作参考，这里关注内部极小值数量
    local_minima_count = int(len(prom_idx))

    # 围绕全局极小点的连续单调吸引域（左侧梯度 <= 0 / 损失递减，右侧梯度 >= 0 / 损失递增）
    left_idx = idx_min
    while left_idx > 0 and losses[left_idx - 1] >= losses[left_idx] - 1e-15 * span:
        left_idx -= 1
    right_idx = idx_min
    while right_idx < len(losses) - 1 and losses[right_idx + 1] >= losses[right_idx] - 1e-15 * span:
        right_idx += 1

    basin_left_s = float(shifts[left_idx])
    basin_right_s = float(shifts[right_idx])
    basin_width_s = basin_right_s - basin_left_s

    # 以梯度符号严格正确的连续区间再核验一次
    g_left = idx_min
    while g_left > 0 and grads[g_left - 1] <= 0.0:
        g_left -= 1
    g_right = idx_min
    while g_right < len(shifts) - 1 and grads[g_right + 1] >= 0.0:
        g_right += 1
    grad_basin_width_s = float(shifts[g_right] - shifts[g_left])

    # 小位移曲率（二次多项式拟合 L(dt) ≈ a*dt^2 + b*dt + c -> d2L/dt2 = 2a）
    def _fit_curv(half_win: float) -> float:
        m = np.abs(shifts) <= half_win + 1e-12
        if np.sum(m) < 5:
            return float("nan")
        coef = np.polyfit(shifts[m], losses[m], 2)
        return float(2.0 * coef[0])

    curv_0p02 = _fit_curv(0.02)
    curv_0p05 = _fit_curv(0.05)

    # 归一化无量纲曲率（除以 |dt|=0.5 s 处的典型失配尺度）
    idx_m05 = int(np.argmin(np.abs(shifts + 0.5)))
    idx_p05 = int(np.argmin(np.abs(shifts - 0.5)))
    ref_scale = max(0.5 * (losses[idx_m05] + losses[idx_p05]) - loss_min, 1e-18)
    norm_curv_0p02 = float(curv_0p02 / ref_scale)

    def _grad_at(val_s: float) -> float:
        idx = int(np.argmin(np.abs(shifts - val_s)))
        return float(grads[idx])

    return {
        "global_min_shift_s": shift_min,
        "abs_min_bias_s": abs(shift_min),
        "min_loss": loss_min,
        "max_loss": float(np.max(losses)),
        "local_minima_count_prom": local_minima_count,
        "local_minima_count_raw": int(len(raw_min_idx)),
        "basin_left_s": basin_left_s,
        "basin_right_s": basin_right_s,
        "basin_width_s": basin_width_s,
        "basin_width_cycles": float(basin_width_s / t0_period_s),
        "grad_basin_width_s": grad_basin_width_s,
        "grad_basin_width_cycles": float(grad_basin_width_s / t0_period_s),
        "curvature_0p02_s2": curv_0p02,
        "curvature_0p05_s2": curv_0p05,
        "norm_curvature_0p02": norm_curv_0p02,
        "grad_at_pos_0p02": _grad_at(0.02),
        "grad_at_pos_0p05": _grad_at(0.05),
        "grad_at_pos_0p20": _grad_at(0.20),
        "grad_at_pos_0p50": _grad_at(0.50),
    }


def self_check_identities(device: torch.device | str = "cuda") -> dict:
    """运行 M4 代数去偏恒等式与 M6b 平衡 Sinkhorn 有限差分梯度自检。"""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    base_8p5, taper, _ = load_frozen_wavelet("8p5", device=dev, dtype=torch.float64)
    obs = base_8p5.view(1, -1, 1)
    syn = (shift_trace(base_8p5, 0.12) * taper).view(1, -1, 1)

    suite64 = AblationLossSuite("8p5", device=dev, dtype=torch.float64)
    a, b, cost, _, _ = suite64._m5_features(syn, obs)
    a_flat = a.flatten(0, 1)
    t_ab = suite64.ws_m5._transport_cost(a_flat, b, cost, "check_ab")
    t_aa = suite64.ws_m5._transport_cost(a_flat, a_flat, cost, "check_aa")
    t_bb = suite64.ws_m5._transport_cost(b, b, cost, "check_bb")
    m_a = a_flat.sum(dim=1)
    m_b = b.sum(dim=1)
    eps = suite64.ws_m5.epsilon
    debiased_from_t = t_ab - 0.5 * (t_aa + t_bb) + 0.5 * eps * (m_a - m_b).square()
    div_direct = suite64.ws_m5.divergence(a_flat, b, cost)
    m4_identity_rel_err = float(
        ((debiased_from_t - div_direct).abs() / div_direct.abs().clamp_min(1e-12)).max()
    )

    # M6b 平衡 Sinkhorn 解析梯度的中心有限差分自检（FP64 下对 dt 求导）
    dt_param = torch.tensor(0.12, device=dev, dtype=torch.float64, requires_grad=True)
    syn64 = (shift_trace(base_8p5, dt_param) * taper).view(1, -1, 1)
    loss_m6b = suite64.trace_loss("M6b", syn64, obs).sum()
    (g_auto,) = torch.autograd.grad(loss_m6b, dt_param)
    h = 1e-5
    with torch.no_grad():
        lp = suite64.trace_loss(
            "M6b", (shift_trace(base_8p5, 0.12 + h) * taper).view(1, -1, 1), obs
        ).sum()
        lm = suite64.trace_loss(
            "M6b", (shift_trace(base_8p5, 0.12 - h) * taper).view(1, -1, 1), obs
        ).sum()
    g_fd = float((lp - lm).item() / (2.0 * h))
    m6b_fd_rel_err = abs(float(g_auto.item()) - g_fd) / max(abs(g_fd), 1e-12)

    assert float(t_bb.min().item()) > 0.0, "M4 T(b,b) 必须严格大于 0"
    assert m4_identity_rel_err < 1e-5, f"M4 去偏恒等式误差过大: {m4_identity_rel_err}"
    assert m6b_fd_rel_err < 1e-4, f"M6b 有限差分梯度误差过大: {m6b_fd_rel_err}"

    return {
        "m4_t_bb_mean": float(t_bb.mean().item()),
        "m4_debias_identity_rel_err": m4_identity_rel_err,
        "m6b_grad_auto": float(g_auto.item()),
        "m6b_grad_fd": g_fd,
        "m6b_fd_rel_err": m6b_fd_rel_err,
    }


def sinkhorn_extra_halfstep_trace_loss(
    ws: Misfit_WS_dUOT, syn: torch.Tensor, obs: torch.Tensor
) -> torch.Tensor:
    """诊断辅助：对 Misfit_WS_dUOT 在退出循环后补一次 f 更新以评估半步滞后误差。"""
    nshot, nt, nrec = syn.shape
    obs_state = ws._prepare_observed(obs)
    syn_in = syn / obs_state["safe_peak"] if obs_state["safe_peak"] is not None else syn
    a, times = ws.scattering_weights(syn_in, amplitude_floor=obs_state["floor_tensor"])
    if obs_state["obs_mass"] is not None:
        a = (a / obs_state["obs_mass"]).clamp_min(1e-12)
    cost = 0.5 * (times[:, None] - times[None, :]).square()
    a_flat = a.flatten(0, 1)
    b_flat = obs_state["weights"]
    eps = ws.epsilon
    rho = ws.rho
    contraction = rho / (rho + eps)
    scaled_cost = cost / eps

    def _core_halfstep(x, y):
        with torch.no_grad():
            lx, ly = x.log(), y.log()
            f = torch.zeros_like(x)
            g = torch.zeros_like(y)
            for it in range(1, ws.max_iter + 1):
                uf = -contraction * eps * torch.logsumexp((ly + g / eps)[:, None, :] - scaled_cost, dim=2)
                ug = -contraction * eps * torch.logsumexp((lx + uf / eps)[:, :, None] - scaled_cost, dim=1)
                if it % 8 == 0 or it == ws.max_iter:
                    res = float(torch.maximum((uf - f).abs().amax(dim=1), (ug - g).abs().amax(dim=1)).max())
                    metric = res / eps if ws.relative_tolerance else res
                    if metric <= ws.tolerance:
                        f, g = uf, ug
                        break
                f, g = uf, ug
            # 补半步对称刷新：先再更新一次 f 匹配已收敛的 g，再轻微回看滞后量
            f = -contraction * eps * torch.logsumexp((ly + g / eps)[:, None, :] - scaled_cost, dim=2)
            g = -contraction * eps * torch.logsumexp((lx + f / eps)[:, :, None] - scaled_cost, dim=1)
            f = -contraction * eps * torch.logsumexp((ly + g / eps)[:, None, :] - scaled_cost, dim=2)
        ma = -rho * (x * torch.expm1(-f / rho)).sum(dim=1)
        mb = -rho * (y * torch.expm1(-g / rho)).sum(dim=1)
        log_plan = (x.log() + f / eps)[:, :, None] + (y.log() + g / eps)[:, None, :] - scaled_cost
        pm = torch.logsumexp(log_plan.flatten(1), dim=1).exp()
        return ma + mb - eps * pm

    cross = _core_halfstep(a_flat, b_flat)
    self_a = _core_halfstep(a_flat, a_flat)
    with torch.no_grad():
        self_b = _core_halfstep(b_flat, b_flat)
    div = cross - 0.5 * (self_a + self_b)
    return div.reshape(nshot, nrec, -1).mean(dim=2)
