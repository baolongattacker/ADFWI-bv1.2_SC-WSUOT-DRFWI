"""独立 25 m Marmousi 声学失配实验。速度为 m/s，压力记录排列为 [炮, 时间, 道]。"""

import hashlib
import json
import math
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.signal import butter, correlate, hilbert, sosfiltfilt
import torch

RUN = Path(__file__).resolve().parent
REPO = RUN.parents[2]
FROZEN = RUN / "frozen"
LOGS = RUN / "logs"
RESULTS = RUN / "results"
STATUS_PATH = LOGS / "status.json"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RUN.parent))

from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.survey import Receiver, Source, Survey
from workflow._step_guard import PhysicalStepGuard, StepRejected

DEVICE = torch.device("cuda:0")
CONFIG = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
EFFECTIVE = CONFIG["effective"]
ARMS = CONFIG["arms"]
HYBRID = "ws_hybrid_2d"




def save_json(path, data):
    """以原子替换写入本实验的 JSON，供后台状态检查直接读取。"""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def update_status(phase, **fields):
    """记录当前阶段、时间和后台 PID。时间用启动器设定的本地时区。"""
    status = dict(phase=phase, pid=os.getpid(), updated_at=datetime.now().astimezone().isoformat(), **fields)
    save_json(STATUS_PATH, status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def load_model():
    """从只读模型二进制读入 [z,x] Vp、密度并计算一维线性初模。"""
    model = CONFIG["model"]
    directory = Path(model["source_directory"])
    stride_z, stride_x = model["stride_zx"]
    arrays, provenance = {}, {}
    for field in ("vp", "rho"):
        path = directory / f"{field}_00221_00601_12.5m.bin"
        raw = np.fromfile(path, dtype=model["input_dtype"])
        arrays[field] = raw.reshape(model["input_shape_zx"], order=model["input_order"])[::stride_z, ::stride_x].copy()
        if arrays[field].shape != tuple(model["shape_zx"]) or not np.isfinite(arrays[field]).all():
            raise ValueError(f"{field} 网格尺寸或有限性错误")
        provenance[field] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 minimum=float(arrays[field].min()), maximum=float(arrays[field].max()))
    vp_true, rho = arrays["vp"], arrays["rho"]
    water_rows = model["water_rows"]
    water = model["water_velocity_m_s"]
    if not np.all(vp_true[:water_rows] == water) or rho.min() <= 0.0:
        raise ValueError("原始模型水层速度或密度未通过检查")
    z_m = np.arange(vp_true.shape[0]) * model["dz_m"]
    x_m = np.arange(vp_true.shape[1]) * model["dx_m"]
    sediment_true = vp_true[water_rows:]
    sediment_z = z_m[water_rows:]
    design = np.column_stack((np.ones_like(sediment_z), sediment_z))
    # 各深度的横向网格点数相同，拟合各行均值等价于对全部沉积层样点最小二乘。
    coefficients = np.linalg.lstsq(design, sediment_true.mean(axis=1, dtype=np.float64), rcond=None)[0]
    fitted = design @ coefficients
    clipped = np.clip(fitted, *model["initial_clip_m_s"])
    vp_init = np.full_like(vp_true, water)
    vp_init[water_rows:] = clipped[:, None]
    sediment_mean = float(sediment_true.mean(dtype=np.float64))
    fit = dict(intercept_m_s=float(coefficients[0]), slope_m_s_per_m=float(coefficients[1]),
               sediment_true_mean_m_s=sediment_mean, before_clip_mean_m_s=float(fitted.mean()),
               after_clip_mean_m_s=float(clipped.mean()),
               before_clip_bias_m_s=float(fitted.mean()) - sediment_mean,
               after_clip_bias_m_s=float(clipped.mean()) - sediment_mean,
               frozen_fp32_bias_m_s=float(vp_init[water_rows:].mean(dtype=np.float64)) - sediment_mean,
               clipped_sediment_row_count=int(np.count_nonzero(clipped != fitted)))
    return dict(vp_true=vp_true, vp_init=vp_init, rho=rho, x_m=x_m, z_m=z_m), provenance, fit


def check_cfl(dt_s, true_vmax):
    """计算四阶均匀交错网格 CFL 指标，最大速度覆盖真模与反演速度界。"""
    model = CONFIG["model"]
    vmax = max(true_vmax, model["inversion_clip_m_s"][1])
    # 四阶差分符号在 Nyquist 处为二阶的 7/6，二维需合并两个方向。
    directional_sum = vmax * dt_s * math.hypot(1 / model["dx_m"], 1 / model["dz_m"])
    return dict(vmax_m_s=vmax, x=vmax * dt_s / model["dx_m"], z=vmax * dt_s / model["dz_m"],
                directional_sum=directional_sum, directional_sum_limit=6 / 7,
                passed=directional_sum <= 6 / 7)


def make_wavelet(dt_s, nt):
    """构造 t=0 起算的零相位带通 Ricker，返回实际 FP32 子波及功率谱诊断。"""
    spec = CONFIG["wavelet"]
    t_s = np.arange(nt) * dt_s
    argument = (np.pi * spec["ricker_f0_hz"] * (t_s - spec["delay_s"])) ** 2
    ricker = (1.0 - 2.0 * argument) * np.exp(-argument)
    sos = butter(spec["butterworth_order"], spec["bandpass_hz"], btype="bandpass", fs=1 / dt_s, output="sos")
    pulse = sosfiltfilt(sos, ricker).astype(np.float32)
    nfft = 32768
    frequencies = np.fft.rfftfreq(nfft, dt_s)
    energy = np.abs(np.fft.rfft(pulse, nfft)) ** 2
    cumulative = energy.cumsum() / energy.sum()
    peak, f95, f99 = [float(frequencies[i]) for i in (energy.argmax(), cumulative.searchsorted(.95),
                                                    cumulative.searchsorted(.99))]
    amplitude = float(np.max(np.abs(pulse)))
    spacing = max(CONFIG["model"]["dx_m"], CONFIG["model"]["dz_m"])
    ppw = {str(speed): {label: speed / (spacing * frequency)
                        for label, frequency in (("f_peak", peak), ("f95", f95), ("f99", f99))}
           for speed in (1400, 1500)}
    qc = dict(f_peak_hz=peak, f95_hz=f95, f99_hz=f99, spectrum_fft_samples=nfft,
              peak_absolute_amplitude=amplitude, first_sample=float(pulse[0]), last_sample=float(pulse[-1]),
              first_over_peak=float(abs(pulse[0])) / amplitude, last_over_peak=float(abs(pulse[-1])) / amplitude,
              ppw=ppw)
    return t_s, pulse, qc


def make_operator(vp, rho, geom, pulse, cells, *, trainable=False):
    """以固定密度和 4800 m/s PML 参考速度构造原生 ADFWI 声学传播器。"""
    model = CONFIG["model"]
    pml = CONFIG["pml"]
    nz, nx = vp.shape
    dt_s = EFFECTIVE["dt_s"]
    source = Source(len(pulse), dt_s, CONFIG["wavelet"]["ricker_f0_hz"])
    source.add_sources(geom["source_x"], geom["source_z"], pulse, "mt", np.eye(3))
    receiver = Receiver(len(pulse), dt_s)
    receiver.add_receivers(geom["receiver_x"], geom["receiver_z"], "pr")
    acoustic = AcousticModel(0, 0, nx, nz, model["dx_m"], model["dz_m"], vp, rho,
                            vp_grad=trainable, auto_update_rho=False, auto_update_vp=False,
                            free_surface=pml["free_surface"], abc_type=pml["kind"], nabc=cells, device=DEVICE)
    operator = AcousticPropagator(acoustic, Survey(source, receiver), device=DEVICE)
    operator.boundary_condition(vmax=pml["reference_velocity_m_s"])
    operator.record_velocity = False
    return operator


@torch.no_grad()
def pressure(operator, purpose, shot_index=None):
    """正演固定模型，返回有限的 FP32 压力记录，可按炮切片。"""
    prediction = operator.forward(shot_index=shot_index, checkpoint_segments=0)["p"]
    if not bool(torch.isfinite(prediction).all()):
        raise FloatingPointError(f"{purpose}: 压力记录含非有限值")
    return prediction


def pml_error(candidate, reference, far, late):
    """E_PML 为相同压力样点上的 L2 差范数与参考 L2 范数之比。"""
    ref = reference.astype(np.float64)
    diff = candidate.astype(np.float64) - ref
    ref_per_trace = np.einsum("str,str->sr", ref, ref)
    diff_per_trace = np.einsum("str,str->sr", diff, diff)

    def ratio(num, denom):
        if denom <= 0.0:
            raise FloatingPointError("PML 比较子集中的参考压力能量为零")
        return float(np.sqrt(num / denom))

    return dict(global_relative_l2=ratio(diff_per_trace.sum(), ref_per_trace.sum()),
                far_relative_l2=ratio(diff_per_trace[far].sum(), ref_per_trace[far].sum()),
                late_relative_l2=ratio(np.square(diff[:, late]).sum(), np.square(ref[:, late]).sum()),
                far_and_late_relative_l2=ratio(np.square(diff[:, late].transpose(0, 2, 1)[far]).sum(),
                                              np.square(ref[:, late].transpose(0, 2, 1)[far]).sum()),
                reference_finite=True, candidate_finite=True)


def cycle_skip(prediction, reference, offset_m, dt_s, f_peak, ntrain):
    """时移为观测主包络窗同初模包络的局部归一互相关峰，正值表示初模较晚。"""
    observed_envelope = np.abs(hilbert(reference, axis=1))
    predicted_envelope = np.abs(hilbert(prediction, axis=1))
    max_lag = round(1.0 / dt_s)
    half_window = round(2.0 / (dt_s * f_peak))
    nt = reference.shape[1]
    lag_s = np.full(offset_m.shape, np.nan)
    score = np.full_like(lag_s, np.nan)
    edge = np.zeros(lag_s.shape, dtype=bool)
    center_s = np.zeros_like(lag_s)
    for s, r in np.ndindex(lag_s.shape):
        ref, pred = observed_envelope[s, :, r], predicted_envelope[s, :, r]
        center = int(ref.argmax())
        center_s[s, r] = center * dt_s
        left, right = max(0, center - half_window), min(nt, center + half_window + 1)
        lo, hi = max(0, left - max_lag), min(nt, right + max_lag)
        event = ref[left:right].astype(np.float64)
        search = pred[lo:hi].astype(np.float64)
        cumulative = np.concatenate(([0.0], np.cumsum(search ** 2)))
        norms = np.sqrt(np.maximum(cumulative[len(event):] - cumulative[:-len(event)], 0.0)) * np.linalg.norm(event)
        if not (norms > 0.0).any():
            continue
        correlation = np.divide(correlate(search, event, mode="valid", method="fft"), norms,
                                out=np.full_like(norms, -np.inf), where=norms > 0.0)
        index = int(correlation.argmax())
        # 滞后按采样间隔记录；同时落盘峰值分数与搜索边界标志，便于复核事件歧义。
        lag_s[s, r] = (lo + index - left) * dt_s
        score[s, r] = min(1.0, float(correlation[index]))
        edge[s, r] = index in (0, len(correlation) - 1)
    chi = 2.0 * f_peak * np.abs(lag_s)
    np.savez(FROZEN / "step0_lag.npz", lag_s=lag_s, chi=chi, envelope_correlation=score,
             search_edge=edge, observed_packet_center_s=center_s, offset_m=offset_m)
    return summarize_cycle_skip(lag_s, score, edge, offset_m, dt_s, f_peak, ntrain)


def summarize_cycle_skip(lag_s, score, edge, offset_m, dt_s, f_peak, ntrain):
    """根据已计算的 [炮, 道] 时移秒数统计半周期越界比例。"""
    chi = 2.0 * f_peak * np.abs(lag_s)
    valid = np.isfinite(chi)
    train = np.arange(lag_s.shape[0])[:, None] < ntrain
    train = np.broadcast_to(train, lag_s.shape)
    far = offset_m > CONFIG["pml"]["far_offset_m_exclusive"]

    def summarize(mask):
        included = mask & valid
        count = int(included.sum())
        abs_lags = np.abs(lag_s[included])
        return dict(total_traces=int(mask.sum()), matched_traces=count,
                    over_half_period_traces=int(np.count_nonzero(chi[included] > 1.0)),
                    over_half_period_ratio=float(np.mean(chi[included] > 1.0)) if count else None,
                    median_abs_shift_s=float(np.median(abs_lags)) if count else None,
                    max_abs_shift_s=float(abs_lags.max()) if count else None,
                    median_envelope_correlation=float(np.median(score[included])) if count else None,
                    search_edge_traces=int(edge[included].sum()))

    return dict(method="主观测包络峰附近的局部归一包络互相关",
                  max_search_lag_s=round(1.0 / dt_s) * dt_s, window_half_width_s=round(2.0 / (dt_s * f_peak)) * dt_s,
                  half_period_s=.5 / f_peak, far_offset_m_exclusive=CONFIG["pml"]["far_offset_m_exclusive"],
                  global_all_shots=summarize(np.ones_like(valid)), far_all_shots=summarize(far),
                  global_train=summarize(train), far_train=summarize(far & train),
                  global_holdout=summarize(~train), far_holdout=summarize(far & ~train))


def peak_normalized_l2(syn, obs):
    """按固定观测道峰值归一，以 [炮,时间,道] 样点求和，时间权重为 dt 秒。"""
    obs_peak = obs.abs().amax(dim=1, keepdim=True)
    safe_peak = torch.where(obs_peak > 0, obs_peak, 1.0)
    return 0.5 * EFFECTIVE["dt_s"] * ((syn - obs) / safe_peak).square().sum()


def raw_relative_l2(syn, obs):
    """全部独立留出炮使用原始压力的 ||syn-obs||₂/||obs||₂。"""
    obs = obs.double()
    denominator = torch.linalg.vector_norm(obs)
    if not bool(denominator > 0):
        raise FloatingPointError("留出炮参考压力范数为零")
    return float(torch.linalg.vector_norm(syn.double() - obs) / denominator)


def make_ws(rho, *, training=False, ntrain=None):
    """直接构造冻结 WS-dUOT，训练按全局炮号切片并启用固定观测缓存。"""
    cfg = dict(CONFIG["ws_duot"], cache_observed=training and CONFIG["ws_duot"]["cache_observed"])
    return Misfit_WS_dUOT(dt=EFFECTIVE["dt_s"], rho=rho, time_bin=EFFECTIVE["time_bin"],
                          total_shots=ntrain, **cfg)


@torch.no_grad()
def project_velocity(vp, bounds):
    """限制网格速度 [z,x]，保留非有限候选供步长护栏拒绝。"""
    if bool(torch.isfinite(vp).all()):
        vp.clamp_(*bounds)
    return vp


@torch.no_grad()
def calibrate_learning_rate(vp, optimizer, guard, bounds, target, tolerance):
    """用实际 FP32 Adam 试探和投影标定首步 RMS，全部试探回滚 Vp 与 Adam。"""
    previous = vp.detach().clone()
    fresh_adam = deepcopy(optimizer.state_dict())

    def trial(rate):
        vp.copy_(previous)
        optimizer.load_state_dict(deepcopy(fresh_adam))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.step()
        candidate = project_velocity(vp, bounds)
        return guard.inspect(previous, candidate)

    try:
        low, high = 0.0, target
        for _ in range(32):
            measured = trial(high).get("rms_m_s", math.nan)
            if not math.isfinite(measured):
                raise FloatingPointError("首步标定试探出现非有限速度")
            if measured >= target:
                break
            low, high = high, high * 2.0
        else:
            raise RuntimeError("Adam 首步找不到 5 m/s RMS 的标定区间")
        for _ in range(40):
            rate = (low + high) / 2.0
            report = trial(rate)
            error = report["rms_m_s"] - target
            if abs(error) <= tolerance:
                if report["reasons"]:
                    raise RuntimeError(f"精确标定首步未满足物理护栏: {report}")
                return rate
            if error < 0:
                low = rate
            else:
                high = rate
        raise RuntimeError("Adam 首步 RMS 未达到指定标定精度")
    finally:
        vp.copy_(previous)
        optimizer.load_state_dict(fresh_adam)


@torch.no_grad()
def model_metrics(vp, vp_true, sediment, deep):
    """计算速度误差，RMSE 及有符号均值偏差均为 m/s，深层掩码含上下界。"""
    error = vp.double() - vp_true.double()
    return dict(sediment_rmse_m_s=float(error[sediment].square().mean().sqrt()),
                deep_rmse_m_s=float(error[deep].square().mean().sqrt()),
                sediment_mean_bias_m_s=float(error[sediment].mean()))


def append_history(path, row):
    """追加一行完整 JSON，保留已完成步骤供后台查看。"""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def plot_results(model, finals, summaries):
    """统一坐标和色标绘制终模、残差、收敛曲线及三条实际网格深度剖面。"""
    import matplotlib.pyplot as plt

    x = model["x_m"] / 1000.0
    z = model["z_m"] / 1000.0
    true, initial = model["vp_true"], model["vp_init"]
    titles = {"l2": "L2", "ws_to_l2": "WS to L2", "ws_rho040": "WS, rho=0.040",
              HYBRID: "WS + scheduled L2"}
    colors = dict(zip(ARMS, ("#135f8c", "#d25b25", "#1b845b", "#922878")))

    def section(ax, values, title, cmap, lo, hi):
        image = ax.pcolormesh(x, z, values, shading="nearest", cmap=cmap, vmin=lo, vmax=hi)
        ax.set(xlim=(x[0], x[-1]), ylim=(z[-1], z[0]), aspect="equal",
               title=title, xlabel="Distance (km)", ylabel="Depth (km)")
        return image

    fig, axes = plt.subplots(3, 2, figsize=(12, 8.8), layout="constrained")
    panels = [("True", true), ("Initial", initial)] + [(titles[arm], vp) for arm, vp in finals.items()]
    for ax, (title, values) in zip(axes.flat, panels):
        image = section(ax, values, title, "viridis", 1500, 4700)
    fig.colorbar(image, ax=axes, label="Vp (m/s)", extend="both", shrink=.82)
    fig.savefig(RUN / "velocity_comparison.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.0), layout="constrained")
    for ax, (arm, vp) in zip(axes.flat, finals.items()):
        image = section(ax, vp - true, titles[arm], "RdBu_r", -800, 800)
    fig.colorbar(image, ax=axes, label="Vp - Vp true (m/s)", extend="both", shrink=.82)
    fig.savefig(RUN / "residual_comparison.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
    for ax, (key, label) in zip(axes[0], (("sediment_rmse_m_s", "Sediment RMSE (m/s)"),
                                          ("deep_rmse_m_s", "Depth 2.0–2.75 km RMSE (m/s)"),
                                          ("holdout_raw_relative_l2", "Four-shot scattered holdout relative L2"))):
        for arm, result in summaries.items():
            series = [(row["step"], row[key]) for row in result["history"] if key in row]
            steps, values = zip(*series)
            ax.plot(steps, values, color=colors[arm], label=titles[arm],
                    marker="o" if key == "holdout_raw_relative_l2" else None, markersize=2.5)
        ax.set(xlabel="Adam step", ylabel=label)
        ax.grid(alpha=.2)
    for ax, position in zip(axes[1], (1.5, 3.75, 6.0)):
        column = int(np.argmin(np.abs(x - position)))
        ax.plot(true[:, column], z, color="black", label="True")
        ax.plot(initial[:, column], z, color="0.5", linestyle="--", label="Initial")
        for arm, vp in finals.items():
            ax.plot(vp[:, column], z, color=colors[arm], label=titles[arm])
        ax.set(xlim=(1250, 4900), ylim=(z[-1], z[0]), title=f"x = {position:g} km",
               xlabel="Vp (m/s)", ylabel="Depth (km)")
        ax.grid(alpha=.2)
    axes[1, 2].legend(fontsize=8, loc="lower left")
    fig.savefig(RUN / "curves_and_profiles.png", dpi=300)
    plt.close(fig)
