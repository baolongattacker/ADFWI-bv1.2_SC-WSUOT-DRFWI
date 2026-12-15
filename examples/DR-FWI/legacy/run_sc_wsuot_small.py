"""SC-WSUOT-DRFWI 的层状异常体小规模验证。用 --help 查看各阶段。"""

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import butter, sosfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ADFWI.dip import DIP_AcousticFWI, DIP_AcousticModel
from ADFWI.dip.model.CNN import CNN
from ADFWI.dip.model.Unet import UNet
from ADFWI.fwi import AcousticFWI
from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator, GradProcessor
from ADFWI.survey import Receiver, SeismicData, Source, Survey
from ADFWI.utils.wavelets import wavelet


NZ, NX = 64, 128
DX = DZ = 12.5
MODEL_EXTENT = (-0.5 * DX, (NX - 0.5) * DX, (NZ - 0.5) * DZ, -0.5 * DZ)
DT, NT = 0.002, 800
F0, SOURCE_DELAY = 8., 0.20
VP_BOUND = (1300., 3300.)
SOURCE_X = np.arange(12, 118, 15)
RECEIVER_X = np.arange(2, 128, 4)
ACQUISITION_Z = 2
NABC, CHECKPOINT_SEGMENTS = 20, 4
# 硬基准速度可能顶到 3300 m/s。增厚吸收层，避免窄层的离散阻尼使晚时波场发散。
HARD_NABC = 40
SEED = 1234
ITERATIONS, SAVE_INTERVAL = 100, 25
CANDIDATES = ((5., 1550., 2550.), (6., 1550., 2550.), (6., 1350., 2350.))
# 依次筛选最小偏移距 m 和深层初模偏差 m/s。-600 仅用于浅层准确的候选。
HARD_CANDIDATES = ((6., 1350., 2350., 600., 0.), (6., 1350., 2350., 500., 0.),
                   (6., 1950., 2300., 0., -600.))
CASES = ("grid_l2", "dip_l2", "grid_ws_duot", "dip_ws_duot")
CASE_LABELS = ("Grid + L2", "DIP + L2", "Grid + WS-dUOT", "DIP + WS-dUOT")
WS_CONFIG = dict(frequencies=(6., 9., 12.), J=6, epsilon=0.0036, rho=0.09,
                 time_bin=10, chunk_size=128, max_iter=256, tolerance=1e-5)
WS_FINE_CONFIG = dict(frequencies=(6., 9., 12.), J=4, epsilon=0.0009, rho=0.09,
                      time_bin=4, chunk_size=128, max_iter=512, tolerance=1e-5)
WS_SHARP_CONFIG = dict(WS_FINE_CONFIG, J=3, time_bin=2, epsilon=0.0004, chunk_size=64,
                       max_iter=1536, tolerance=1e-7)
HARD_FINE_CNN = "dip_hard_refine_fine_cnn_l2"
HARD_SMOOTH_GRID = "grid_hard_refine_smooth_l2"
HARD_NO_SMOOTH_GRID = "grid_hard_refine_nosmooth_l2"
HARD_LBFGS_GRID = "grid_hard_refine_lbfgs_l2"
HARD_ILLUM_GRID = "grid_hard_refine_smooth_illum_l2"
HARD_GRID_CASES = (HARD_NO_SMOOTH_GRID, HARD_LBFGS_GRID, HARD_ILLUM_GRID)
LBFGS_TIKHONOV_WEIGHT = 0.05
LBFGS_BOUND_MARGIN_M_S = 25.
HARD_REFINE_CASES = ("dip_hard_refine_ws_sharp", "dip_hard_refine_l2", "grid_hard_refine_l2",
                     HARD_FINE_CNN, HARD_SMOOTH_GRID)
HARD_COSINE = "dip_hard_cosine_ws_duot"
HARD_REFINE_ITERATIONS = 50
FOLLOWUP_CASES = ("dip_unet_high_lr_l2", "dip_unet_high_lr_ws_duot", "dip_unet_long_ws_duot", "dip_cnn_ws_duot",
                  "dip_cnn_weighted_ws_duot", "grid_weighted_ws_duot", "grid_refine_l2")
PHASE3_CASES = ("dip_cnn_l2", "dip_cnn_lr1e4_l2", "dip_cnn_lr1e4_ws_duot", "grid_refine_ws_fine",
                "dip_cnn_refine_ws_fine", "dip_cnn_refine_l2")
CNN_REPLAY = "dip_cnn_restore_ws_duot"
PHASE4_CASES = {"dip_cnn_multiscale_ws_duot": {},
                "dip_cnn_multiscale_trace_ws_duot": dict(trace_normalize=True),
                "dip_cnn_multiscale_trace_gain_ws_duot": dict(trace_normalize=True, time_gain_power=0.5)}
PHASE4_SWITCH, PHASE4_COARSE_LR, PHASE4_FINE_LR = 60, 1e-4, 5e-5
DEPTH_BANDS = ((0, 4), (4, 14), (14, 34), (34, NZ))


def save_json(path, value):
    """先写同目录临时文件，再发布完整 JSON。"""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_npz(path, **arrays):
    """保存实验数组；中途退出时保留上一份完整快照。"""
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    temporary.replace(path)


def sha256(path):
    """计算数据或配置文件的指纹，用于核对各组输入。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_survey(source_wavelet):
    """用已知震源子波以及以网格索引表示的炮检位置建立声学观测系统。"""
    source = Source(NT, DT, F0)
    for ix in SOURCE_X:
        source.add_source(int(ix), ACQUISITION_Z, source_wavelet, "mt", np.eye(3))
    receiver = Receiver(NT, DT)
    receiver.add_receivers(RECEIVER_X, np.full(RECEIVER_X.size, ACQUISITION_Z), "pr")
    return Survey(source, receiver)


class LineSearchGridModel(AcousticModel):
    """逐网格光滑限制 Vp（m/s），让线搜索试探点与目标梯度一致。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        vp_initial = self.vp
        del self.vp
        self.vp_search = vp_initial
        self.forward()

    def forward(self):
        """从 m/s 试探参数重建物理速度，边界附近以 tanh 光滑饱和。"""
        margin = LBFGS_BOUND_MARGIN_M_S
        lower_inner = VP_BOUND[0] + margin
        upper_inner = VP_BOUND[1] - margin
        vp_search = self.vp_search
        # 两个接点的斜率均为 1，内部仍为逐点物理速度更新，且初模严格保持原值。
        vp_lower = lower_inner + margin * torch.tanh((vp_search - lower_inner) / margin)
        vp_upper = upper_inner + margin * torch.tanh((vp_search - upper_inner) / margin)
        vp = torch.where(vp_search < lower_inner, vp_lower, vp_search)
        self.vp = torch.where(vp_search > upper_inner, vp_upper, vp)
        if self.vp.requires_grad:
            self.vp.retain_grad()


class QuadraticTikhonov:
    """vp 为 [z, x] 的 m/s 网格，输出与数据项相加的无量纲平方二阶差分惩罚。"""

    def forward(self, vp):
        # 用 km/s 表示速度，按等距网格索引取二阶差分。固定权重保证相同试探点的目标一致。
        vp_km_s = vp / 1000.
        curvature_x = torch.diff(vp_km_s, n=2, dim=1)
        curvature_z = torch.diff(vp_km_s, n=2, dim=0)
        return self.alphax * curvature_x.square().sum() + self.alphaz * curvature_z.square().sum()


def grid_model(vp, rho, device, trainable=False, *, nabc=NABC, line_search=False):
    """由 [z, x] 的速度 m/s 和密度 kg/m³ 构造网格模型。"""
    model_type = LineSearchGridModel if line_search else AcousticModel
    return model_type(0, 0, NX, NZ, DX, DZ, vp, rho, vp_bound=VP_BOUND,
                         vp_grad=trainable, auto_update_rho=False, auto_update_vp=False,
                         free_surface=False, abc_type="PML", nabc=nabc, device=device)


def make_propagator(model, survey, device):
    """对所有模型应用相同的 PML 阻尼参考速度，单位 m/s。"""
    propagator = AcousticPropagator(model, survey, device=device)
    propagator.boundary_condition(vmax=VP_BOUND[1])
    return propagator


def forward_pressure(vp, rho, survey, device, *, nabc=NABC):
    """生成 [炮, 时间, 道] 的压力记录，用于离线数据与到时诊断。"""
    propagator = make_propagator(grid_model(vp, rho, device, nabc=nabc), survey, device)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="None of the inputs have requires_grad=True.*")
        pressure = propagator.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)["p"]
    pressure = pressure.cpu().numpy()
    if pressure.shape != (len(SOURCE_X), NT, len(RECEIVER_X)) or not np.isfinite(pressure).all():
        raise RuntimeError("压力数据维度错误或含有非有限值")
    return pressure


def make_network(device):
    """构造输出速度增量 m/s 的 U-Net，固定输入并令初始增量严格为零。"""
    torch.manual_seed(SEED)
    network = UNet((NZ, NX), n_layers=2, base_channel=16, unit=1000, device=device).to(device)
    with torch.no_grad():
        network.outc.conv.weight.zero_()
        network.outc.conv.bias.zero_()
    return network


class ZeroInitDeltaNet(torch.nn.Module):
    """从无随机前向的骨干输出中减去固定初值，返回 m/s 速度增量。"""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        with torch.no_grad():
            self.register_buffer("initial_output", backbone().detach().clone())

    def forward(self):
        """初始增量严格为零，梯度沿当前骨干输出传播。"""
        return self.backbone() - self.initial_output


def make_centered_cnn(device, *, initial_state=None, channels=(64, 64, 32)):
    """构造输出 m/s 增量的上采样 CNN，可从冻结的权重和无量纲随机输入定中心。"""
    torch.manual_seed(SEED)
    backbone = CNN((NZ, NX), in_channels=channels, unit=1000, device=device).to(device)
    if initial_state is not None:
        backbone.load_state_dict(initial_state["model"])
        backbone.random_latent_vector = initial_state["latent"]
    # 在运行设备上计算中心，确保初始速度增量严格为零。
    return ZeroInitDeltaNet(backbone)


def rms(values):
    """返回数组的均方根，单位与输入一致。"""
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def plot_preparation(path, data, cutoff):
    """保存速度及震源、观测压力频谱的诊断图。"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for axis, key, title in zip(axes[0], ("vp_true", "vp_init"), ("True Vp", "Initial Vp")):
        image = axis.imshow(data[key], extent=MODEL_EXTENT, vmin=VP_BOUND[0], vmax=VP_BOUND[1])
        axis.set(xlabel="Distance (m)", ylabel="Depth (m)", title=title)
        fig.colorbar(image, ax=axis, label="m/s")
    freq = np.fft.rfftfreq(4096, DT)
    for axis, keys, title in zip(axes[1], (("src_raw", "src_hp"), ("p_raw", "p_hp")),
                                 ("Source spectrum", "Pressure spectrum")):
        raw, highpass = (data[key] for key in keys)
        time_axis = 0
        if raw.ndim == 3:
            time_axis = 1
        raw_power = np.abs(np.fft.rfft(raw, 4096, axis=time_axis)) ** 2
        hp_power = np.abs(np.fft.rfft(highpass, 4096, axis=time_axis)) ** 2
        if raw.ndim == 3:
            raw_power = raw_power.sum(axis=(0, 2))
            hp_power = hp_power.sum(axis=(0, 2))
        scale = raw_power.max()
        axis.plot(freq, raw_power / scale, label="Raw")
        axis.plot(freq, hp_power / scale, label="High-pass")
        axis.axvline(cutoff, color="0.4", linestyle="--")
        axis.set(xlim=(0, 28), xlabel="Frequency (Hz)", ylabel="Relative power", title=title)
        axis.legend()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def prepare_candidate(root, index, device, *, hard=False):
    """保存候选速度 m/s、带限压力和共用采集条件。index 为从 0 起的候选编号。"""
    directory = root / f"candidate_{index + 1}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "config.json").exists():
        config = json.loads((directory / "config.json").read_text())
        if (config.get("baseline_profile") == "hard") != hard:
            raise RuntimeError(f"候选实验配置与当前基准模式不匹配：{directory}")
        return directory
    min_offset, deep_bias = 0., 0.
    nabc = HARD_NABC if hard else NABC
    if hard:
        cutoff, vp_top, vp_bottom, min_offset, deep_bias = HARD_CANDIDATES[index]
    else:
        cutoff, vp_top, vp_bottom = CANDIDATES[index]
    iz, ix = np.mgrid[:NZ, :NX]
    vp_true = np.where(iz < 14, 1950, np.where(iz < 34, 2450, 2900)).astype(np.float32)
    anomaly = ((iz - 24) / 7) ** 2 + ((ix - 80) / 10) ** 2 <= 1
    vp_true[anomaly] += 350
    if deep_bias:
        # 首层与真值一致，深部在无异常体的层状背景上统一加慢速偏差。
        vp_init = np.where(iz < 14, vp_top, np.where(iz < 34, 2450. + deep_bias,
                                                    2900. + deep_bias)).astype(np.float32)
    else:
        vp_init = (vp_top + (vp_bottom - vp_top) * iz / (NZ - 1)).astype(np.float32)
    rho = np.full((NZ, NX), 2000, dtype=np.float32)

    # 同一个因果滤波器分别作用于观测和子波。两条路径应满足线性时不变等价性。
    t, src_raw = wavelet(NT, DT, F0, t0=SOURCE_DELAY)
    sos = butter(4, cutoff, fs=1 / DT, btype="highpass", output="sos")
    src_hp = sosfilt(sos, src_raw)
    p_raw = forward_pressure(vp_true, rho, make_survey(src_raw), device, nabc=nabc)
    p_hp = sosfilt(sos, p_raw, axis=1)
    p_true_replay = forward_pressure(vp_true, rho, make_survey(src_hp), device, nabc=nabc)
    relative_difference = rms(p_hp - p_true_replay) / rms(p_hp)
    if relative_difference >= 1e-4:
        raise RuntimeError(f"高通观测与高通子波正演的相对差为 {relative_difference:.3g}")
    gain = 1. / rms(p_hp)
    source_wavelet = src_hp * gain
    p_obs = (p_hp * gain).astype(np.float32)
    p_init = forward_pressure(vp_init, rho, make_survey(source_wavelet), device, nabc=nabc)
    if hard:
        # 保留炮集坐标和形状。所有失配和到时评估使用同一采集盲区。
        offsets = np.abs(SOURCE_X[:, None] - RECEIVER_X[None, :]) * DX
        trace_mask = offsets >= min_offset
        p_obs *= trace_mask[:, None, :]
        p_init *= trace_mask[:, None, :]

    freq = np.fft.rfftfreq(4096, DT)
    source_power = np.abs(np.fft.rfft(src_hp, 4096)) ** 2
    pressure_power = (np.abs(np.fft.rfft(p_hp, 4096, axis=1)) ** 2).sum(axis=(0, 2))
    peak = float(freq[source_power.argmax()])
    f99 = float(freq[np.searchsorted(np.cumsum(source_power), 0.99 * source_power.sum())])
    config = dict(candidate=index + 1, cutoff_hz=cutoff, vp_init_bounds=[vp_top, vp_bottom],
                  vp_bounds=VP_BOUND, rho_kg_m3=2000, source_delay_s=SOURCE_DELAY, source_f0_hz=F0,
                  shape=[NZ, NX], dx_m=DX, dz_m=DZ, dt_s=DT, nt=NT, nabc=nabc,
                  source_count=len(SOURCE_X), receiver_count=len(RECEIVER_X),
                  source_peak_hz=peak, source_f99_hz=f99, half_period_s=0.5 / peak,
                  source_energy_below_cutoff=float(source_power[freq < cutoff].sum() / source_power.sum()),
                  pressure_energy_below_cutoff=float(pressure_power[freq < cutoff].sum() / pressure_power.sum()),
                  highpass_relative_difference=relative_difference, pressure_gain=gain,
                  batch_size=len(SOURCE_X), checkpoint_segments=CHECKPOINT_SEGMENTS,
                  iterations=ITERATIONS, seed=SEED, adam_lr_grid=10., adam_lr_dip=1e-4,
                  scheduler_step=50, scheduler_gamma=0.75, ws_duot=WS_CONFIG,
                  torch_version=str(torch.__version__), prepare_device=device)
    data = dict(vp_true=vp_true, vp_init=vp_init, rho=rho, p_raw=p_raw, p_hp=p_hp,
                p_obs=p_obs, p_init=p_init, source_wavelet=source_wavelet, src_raw=src_raw,
                src_hp=src_hp, t=t, source_x=SOURCE_X, receiver_x=RECEIVER_X, sos=sos)
    if hard:
        data["trace_mask"] = trace_mask
        config.update(baseline_profile="hard", dip_parameterization="ZeroInit-CNN",
                      min_offset_m=min_offset, deep_vp_bias_m_s=deep_bias,
                      active_traces=int(trace_mask.sum()), total_traces=int(trace_mask.size))
        network = make_centered_cnn("cpu").backbone
        initial_state = dict(model=network.state_dict(), latent=network.random_latent_vector,
                             parameterization="ZeroInit-CNN")
    else:
        # 历史 U-Net 的两组 DIP 复用相同随机输入和 BatchNorm 状态。
        network = make_network("cpu")
        initial_state = dict(model=network.state_dict(), latent=network.random_latent_vector)
    save_npz(directory / "data.npz", **data)
    torch.save(initial_state, directory / "dip_initial.pt")
    plot_preparation(directory / "preparation.png", data, cutoff)
    save_json(directory / "config.json", config)
    print(f"{directory.name} 已准备，{cutoff:g} Hz，半周期 {500 / peak:.1f} ms，"
          f"高通相对差 {relative_difference:.2g}。", flush=True)
    return directory


def arrival_lags(p_obs, p_syn, t):
    """在已知首层速度的首波窗内测长偏移到时差 s 和有符号互相关系数。"""
    lag_samples = np.arange(-50, 126)
    lags = np.full((len(SOURCE_X), len(RECEIVER_X)), np.nan)
    scores = lags.copy()
    for shot, ix_src in enumerate(SOURCE_X):
        for receiver, ix_rcv in enumerate(RECEIVER_X):
            offset = abs(ix_src - ix_rcv) * DX
            if not 500 <= offset <= 1200:
                continue
            center = SOURCE_DELAY + offset / 1950.
            indices = np.flatnonzero((t >= center - 0.055) & (t <= center + 0.085))
            reference = p_obs[shot, indices, receiver].astype(np.float64)
            shifted = p_syn[shot, indices[None, :] + lag_samples[:, None], receiver].astype(np.float64)
            norms = np.linalg.norm(reference) * np.linalg.norm(shifted, axis=1)
            correlation = np.divide((shifted * reference).sum(axis=1), norms,
                                    out=np.zeros_like(norms), where=norms > 0)
            best = int(correlation.argmax())
            if 0 < best < lag_samples.size - 1:
                lags[shot, receiver] = lag_samples[best] * DT
                scores[shot, receiver] = correlation[best]
    return lags, scores


def shift_trace(trace, delay_s):
    """连续插值实现非循环平移。输入为 1D 压力张量，delay_s 单位为秒。"""
    position = torch.arange(trace.numel(), device=trace.device, dtype=trace.dtype) - delay_s / DT
    left = position.floor().long()
    right = left + 1
    next_weight = position - left
    left_value = trace[left.clamp(0, trace.numel() - 1)] * ((left >= 0) & (left < trace.numel()))
    right_value = trace[right.clamp(0, trace.numel() - 1)] * ((right >= 0) & (right < trace.numel()))
    return (1 - next_weight) * left_value + next_weight * right_value


def waveform_l2_curve(trace, delays):
    """在给定的时移 s 上用框架原生 L2 求代表道的损失。"""
    trace = torch.as_tensor(trace, dtype=torch.float64)
    loss_fn = Misfit_waveform_L2(dt=DT)
    return np.array([loss_fn.forward(shift_trace(trace, delay)[None, :, None], trace[None, :, None]).item()
                     for delay in delays])


def qualify_initial(directory, data, config):
    """用长偏移相位差和 L2 局部极小值检验初始跳周。"""
    lags, scores = arrival_lags(data["p_obs"], data["p_init"], data["t"])
    reliable = scores >= 0.8
    skipped = reliable & (np.abs(lags) > config["half_period_s"])
    n_reliable = int(reliable.sum())
    fraction = float(skipped.sum() / max(n_reliable, 1))
    result = dict(reliable_traces=n_reliable, initial_cycle_skipped_fraction=fraction,
                  initial_gate=False)
    save_npz(directory / "initial_arrivals.npz", lags_s=lags, scores=scores, reliable=reliable)
    if n_reliable >= 20 and fraction >= 0.25:
        positions = np.argwhere(skipped)
        median = np.median(np.abs(lags[skipped]))
        order = np.argsort(np.abs(np.abs(lags[skipped]) - median), kind="stable")
        span = max(0.2, float(np.ceil(np.percentile(np.abs(lags[reliable]), 90) / 0.004) * 0.004))
        edge_samples = math.ceil(span / DT)
        for shot, receiver in positions[order]:
            trace = data["p_obs"][shot, :, receiver]
            energy = np.sum(trace.astype(np.float64) ** 2)
            edge_energy = max(np.sum(trace[:edge_samples] ** 2), np.sum(trace[-edge_samples:] ** 2))
            if edge_energy / energy < 0.01:
                break
        else:
            save_json(directory / "initial_gate.json", result)
            return result
        delays = np.linspace(-span, span, 2 * round(span / 0.004) + 1)
        l2 = waveform_l2_curve(trace, delays)
        local_minima = (l2[1:-1] < l2[:-2]) & (l2[1:-1] < l2[2:])
        false_minima = delays[1:-1][local_minima & (np.abs(delays[1:-1]) > 0.5 * config["half_period_s"])]
        result.update(initial_gate=bool(false_minima.size), shot=int(shot), receiver=int(receiver),
                      initial_lag_s=float(lags[shot, receiver]), sweep_span_s=span,
                      l2_false_minima_s=false_minima.tolist())
        save_npz(directory / "l2_shift.npz", delays_s=delays, loss=l2, trace=trace)
        fig, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
        axis.plot(delays * 1000, l2)
        axis.scatter(false_minima * 1000, np.interp(false_minima, delays, l2), label="Off-zero minima")
        axis.set(xlabel="Delay (ms)", ylabel="Native L2", title="L2 cycle-skipping check")
        axis.legend()
        fig.savefig(directory / "l2_shift.png", dpi=145)
        plt.close(fig)
    save_json(directory / "initial_gate.json", result)
    return result


def model_metrics(vp, vp_true, stripe_sigma_x=2):
    """返回 m/s 标度的原始、低波数及竖向连贯横向条带误差。"""
    residual = vp - vp_true
    iz, ix = np.mgrid[:NZ, :NX]
    interior = (iz >= 4) & (iz < NZ - 4) & (ix >= 8) & (ix < NX - 8)
    # 与全域共用 sigma=4 的背景滤波，按 425 m 层界面拆分同一内部评估域。
    illuminated = interior & (iz < 34)
    deep = interior & (iz >= 34)
    background = gaussian_filter(residual, 4)
    outside_anomaly = ((iz - 24) / 12) ** 2 + ((ix - 80) / 15) ** 2 > 1
    stripe_region = interior & outside_anomaly
    vertical_smooth = gaussian_filter1d(residual, sigma=3, axis=0)
    stripes = vertical_smooth - gaussian_filter1d(vertical_smooth, sigma=stripe_sigma_x, axis=1)
    footprint = vertical_smooth - gaussian_filter1d(vertical_smooth, sigma=6, axis=1)
    anomaly = ((iz - 24) / 7) ** 2 + ((ix - 80) / 10) ** 2 <= 1
    # 异常体的对照宿主限在相同内部评估域，排除低照明的两侧边缘。
    host = interior & (iz >= 14) & (iz < 34) & ~anomaly
    return dict(model_rmse_m_s=rms(residual), background_rmse_m_s=rms(background[interior]),
                illuminated_background_rmse_m_s=rms(background[illuminated]),
                deep_background_rmse_m_s=rms(background[deep]),
                stripe_rms_m_s=rms(stripes[stripe_region]), footprint_rms_m_s=rms(footprint[stripe_region]),
                anomaly_contrast_m_s=float(vp[anomaly].mean() - vp[host].mean()),
                stripe_reference_m_s=float(vp_true[stripe_region].mean()))


def evaluate_case(vp, p_syn, data, config, reliable):
    """计算四组共用的速度误差和初始可靠长偏移道的最终时差诊断。"""
    lags, scores = arrival_lags(data["p_obs"], p_syn, data["t"])
    metrics = model_metrics(vp, data["vp_true"])
    valid = reliable & (scores >= 0.8)
    skipped = valid & (np.abs(lags) > config["half_period_s"])
    denominator = max(int(reliable.sum()), 1)
    metrics.update(median_abs_lag_ms=float(np.median(np.abs(lags[valid])) * 1000) if valid.any() else None,
                   cycle_skipped_fraction=float(skipped.sum() / denominator),
                   unresolved_fraction=float((skipped | (reliable & ~valid)).sum() / denominator),
                   pressure_normalized_rmse=rms(p_syn - data["p_obs"]) / rms(data["p_obs"]))
    return metrics, lags, scores


def make_fwi(directory, case, data, device, loss_fn, *, learning_rate=None, network=None, expected_vp=None,
             nabc=NABC, cosine_schedule=None, grad_smooth=0, forw_illumination=False):
    """从冻结的初模、压力和随机输入建立一组原生 ADFWI 反演。"""
    survey = make_survey(data["source_wavelet"])
    observation = SeismicData(survey)
    observation.data = {"p": data["p_obs"]}
    if "trace_mask" in data:
        observation.data_masks = data["trace_mask"][:, None, :]
    vp_init, rho = data["vp_init"], data["rho"]
    line_search = case == HARD_LBFGS_GRID
    if case.startswith("dip_"):
        if network is None:
            dip_initial = torch.load(directory / "dip_initial.pt", map_location=device, weights_only=True)
            if dip_initial.get("parameterization") == "ZeroInit-CNN":
                network = make_centered_cnn(device, initial_state=dip_initial)
            else:
                network = make_network(device)
                network.load_state_dict(dip_initial["model"])
                network.random_latent_vector = dip_initial["latent"]
        model = DIP_AcousticModel(0, 0, NX, NZ, DX, DZ, DIP_model_vp=network,
                                  reparameterization_strategy="vel_diff", reparameterization_inputs="random",
                                  vp_init=vp_init, rho_init=rho, vp_bound=VP_BOUND,
                                  auto_update_rho=False, auto_update_vp=False,
                                  free_surface=False, abc_type="PML", nabc=nabc, device=device)
        fwi_class = DIP_AcousticFWI
        default_rate = 1e-4
    else:
        model = grid_model(vp_init, rho, device, trainable=True, nabc=nabc, line_search=line_search)
        fwi_class = AcousticFWI
        default_rate = 10.
    if expected_vp is None:
        if not np.array_equal(model.get_model("vp"), vp_init):
            raise RuntimeError(f"{case} 初始速度与冻结初模不一致")
    else:
        with torch.no_grad():
            model.forward()
        np.testing.assert_allclose(model.get_model("vp"), expected_vp, rtol=0, atol=0.005)
    rate = default_rate if learning_rate is None else learning_rate
    regularization = {}
    if line_search:
        optimizer = torch.optim.LBFGS([model.vp_search], lr=rate, max_iter=1, history_size=15,
                                     line_search_fn="strong_wolfe")
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=1.)
        regularization = dict(regularization_fn=QuadraticTikhonov(),
                              regularization_weights_x=[LBFGS_TIKHONOV_WEIGHT, 0.],
                              regularization_weights_z=[LBFGS_TIKHONOV_WEIGHT, 0.])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        if cosine_schedule is None:
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.75)
        else:
            period, min_rate = cosine_schedule
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=period, eta_min=min_rate)
    processor = GradProcessor(grad_mute=0, grad_smooth=grad_smooth, norm_grad=False, forw_illumination=forw_illumination)
    propagator = make_propagator(model, survey, device)
    return fwi_class(propagator=propagator, model=model, loss_fn=loss_fn, obs_data=observation,
                     optimizer=optimizer, scheduler=scheduler, gradient_processor=processor,
                     waveform_normalize=False, cache_result=True, cache_result_epoch=1, **regularization)


def load_candidate(directory):
    """载入当前候选的数组和参数。"""
    with np.load(directory / "data.npz") as archive:
        data = dict(archive)
    config = json.loads((directory / "config.json").read_text())
    return data, config


def run_case(directory, case, data, config, device, *, iterations=ITERATIONS, output_directory=None,
             learning_rate=None, network=None, expected_vp=None, ws_config=None, save_network=False,
             ws_transition=None, cosine_min_lr=None, compact_traces=False, grad_smooth=0, forw_illumination=False):
    """保存速度 m/s、原生失配和计时。可按 (已完成轮数, 新步长, 细尺度配置) 切换。"""
    case_directory = (directory if output_directory is None else output_directory) / case
    case_directory.mkdir(parents=True, exist_ok=True)
    metrics_path = case_directory / "metrics.json"
    state_path = case_directory / "model_state.pt"
    if metrics_path.exists() and (not save_network or state_path.is_file()):
        return json.loads(metrics_path.read_text())
    uses_ws = ws_config is not None or case.endswith(("ws_duot", "ws_fine"))
    if uses_ws:
        from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
        trace_mask = torch.as_tensor(data["trace_mask"], device=device) if compact_traces else None
        loss_fn = Misfit_WS_dUOT(DT, **(WS_CONFIG if ws_config is None else ws_config), trace_mask=trace_mask)
    else:
        loss_fn = Misfit_waveform_L2(dt=DT)
    nabc = config["nabc"]
    cosine_schedule = None if cosine_min_lr is None else (iterations, cosine_min_lr)
    fwi = make_fwi(directory, case, data, device, loss_fn, learning_rate=learning_rate,
                   network=network, expected_vp=expected_vp, nabc=nabc, cosine_schedule=cosine_schedule,
                   grad_smooth=grad_smooth, forw_illumination=forw_illumination)
    optimizer = fwi.optimizer[0] if isinstance(fwi.optimizer, list) else fwi.optimizer
    initial_learning_rate = optimizer.param_groups[0]["lr"]
    timings = []
    sinkhorn_residual = []
    sinkhorn_iterations = []
    solvers = [loss_fn] if uses_ws else []
    block_starts = list(range(0, iterations, SAVE_INTERVAL))
    block_rates = []
    closure_evaluations = []
    if ws_transition is not None:
        switch, fine_rate, fine_config = ws_transition
        if not uses_ws or not 0 < switch < iterations:
            raise ValueError("WS-dUOT 切换轮数必须在反演预算内部")
        if switch not in block_starts:
            block_starts.append(switch)
            block_starts.sort()
    on_cuda = torch.device(device).type == "cuda"
    for start, end in zip(block_starts, block_starts[1:] + [iterations]):
        block = end - start
        if ws_transition is not None and start == switch:
            # 仅切换数据失配和步长。保留当前速度、网络权重、Adam 动量与全局轮次。
            loss_fn = Misfit_WS_dUOT(DT, **fine_config)
            fwi.loss_fn = loss_fn
            solvers.append(loss_fn)
            for group in optimizer.param_groups:
                group["lr"] = fine_rate
            print(f"{case} 第 {start + 1} 轮切换至细尺度，lr={fine_rate:g}。", flush=True)
        block_rates.append(optimizer.param_groups[0]["lr"])
        if on_cuda:
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        if not on_cuda and case.startswith("grid_"):
            # CPU 上原生缓存的 NumPy 视图与网格参数共享内存，逐轮存住实际快照。
            for step in range(start, start + block):
                fwi.forward(iteration=1, start_iter=step, batch_size=len(SOURCE_X),
                            checkpoint_segments=CHECKPOINT_SEGMENTS)
                fwi.iter_vp[-1] = fwi.iter_vp[-1].copy()
        else:
            fwi.forward(iteration=block, start_iter=start, batch_size=len(SOURCE_X),
                        checkpoint_segments=CHECKPOINT_SEGMENTS)
        if on_cuda:
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - begin)
        if uses_ws:
            sinkhorn_residual.append(loss_fn.last_residual)
            sinkhorn_iterations.append(loss_fn.last_iterations)
        vp_history = np.asarray(fwi.iter_vp)
        loss_history = np.asarray(fwi.iter_loss)
        if vp_history.shape != (start + block, NZ, NX) or loss_history.shape != (start + block,):
            raise RuntimeError(f"{case} 的快照长度与更新次数不一致")
        if not np.isfinite(vp_history).all() or not np.isfinite(loss_history).all():
            raise RuntimeError(f"{case} 第 {start + block} 轮出现非有限速度或损失")
        schedule = {}
        if ws_transition is not None or cosine_schedule is not None:
            schedule = dict(block_start_update=np.array(block_starts[:len(timings)]) + 1,
                            block_learning_rate=np.array(block_rates))
        if ws_transition is not None:
            schedule["ws_switch_after_update"] = switch
        if isinstance(optimizer, torch.optim.LBFGS):
            closure_evaluations.append(optimizer.state[fwi.model.vp_search]["func_evals"])
            schedule["cumulative_closure_evaluations"] = np.array(closure_evaluations)
        save_npz(case_directory / "history.npz", vp_m_s=vp_history, loss_before_update=loss_history,
                 update=np.asarray(fwi.cache_iter_index) + 1, block_seconds=np.array(timings),
                 sinkhorn_residual_s2=np.array(sinkhorn_residual),
                 sinkhorn_iterations=np.array(sinkhorn_iterations), **schedule)
        print(f"{case} {start + block}/{iterations}，loss={loss_history[-1]:.6g}，"
              f"{timings[-1] / block:.2f} s/it。", flush=True)

    vp_final = vp_history[-1]
    starting_vp = data["vp_init"] if expected_vp is None else expected_vp
    if np.array_equal(vp_final, starting_vp):
        raise RuntimeError(f"{case} 完成后速度仍等于初模")
    p_syn = forward_pressure(vp_final, data["rho"], make_survey(data["source_wavelet"]), device, nabc=nabc)
    if "trace_mask" in data:
        p_syn *= data["trace_mask"][:, None, :]
    with np.load(directory / "initial_arrivals.npz") as initial_arrivals:
        reliable = initial_arrivals["reliable"]
    metrics, lags, scores = evaluate_case(vp_final, p_syn, data, config, reliable)
    metrics.update(iterations=iterations, wall_seconds=sum(timings), last_native_loss=float(loss_history[-1]),
                   initial_learning_rate=initial_learning_rate, device=device)
    if closure_evaluations:
        metrics["closure_evaluations"] = closure_evaluations[-1]
    if uses_ws:
        metrics.update(observation_cache_hits=sum(solver.observation_cache_hits for solver in solvers),
                       observation_cache_misses=sum(solver.observation_cache_misses for solver in solvers))
    save_npz(case_directory / "final.npz", vp=vp_final, p_syn=p_syn, lags_s=lags, scores=scores)
    if save_network:
        # 保存训练权重、冻结输出和确定的网络输入，精修继续使用原初模与原参数化中心。
        network = fwi.model.DIP_model_vp
        backbone = network.backbone if isinstance(network, ZeroInitDeltaNet) else network
        state = dict(model=network.state_dict(), latent=backbone.random_latent_vector.detach(),
                     reference_vp_sha256=hashlib.sha256(data["vp_init"].tobytes()).hexdigest())
        temporary = state_path.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(state_path)
    save_json(metrics_path, metrics)
    return metrics


def load_lock(root):
    """核对冻结的输入指纹，避免后续阶段误用另一套初模或记录。"""
    lock = json.loads((root / "baseline_lock.json").read_text())
    directory = root / lock["directory"]
    for filename, expected in lock["sha256"].items():
        if sha256(directory / filename) != expected:
            raise RuntimeError(f"冻结文件发生变化：{directory / filename}")
    return directory


def run_baseline(root, device, *, hard=False):
    """按配置筛选 Grid 和 DIP 两组 L2 基线，首次合格后冻结模型与观测。"""
    if (root / "baseline_lock.json").exists():
        directory = load_lock(root)
        config = json.loads((directory / "config.json").read_text())
        if (config.get("baseline_profile") == "hard") != hard:
            raise RuntimeError("已冻结的基准与当前模式不匹配，请使用对应输出目录")
        return directory
    entries = []
    candidates = HARD_CANDIDATES if hard else CANDIDATES
    for index in range(len(candidates)):
        directory = prepare_candidate(root, index, device, hard=hard)
        data, config = load_candidate(directory)
        initial_gate = qualify_initial(directory, data, config)
        entry = dict(directory=directory.name, **initial_gate)
        if hard:
            entry.update(min_offset_m=config["min_offset_m"], active_traces=config["active_traces"],
                         deep_vp_bias_m_s=config["deep_vp_bias_m_s"])
        entries.append(entry)
        if initial_gate["initial_gate"]:
            initial_error = model_metrics(data["vp_init"], data["vp_true"])["background_rmse_m_s"]
            metrics = {case: run_case(directory, case, data, config, device) for case in CASES[:2]}
            easy = [case for case, result in metrics.items()
                    if result["background_rmse_m_s"] <= 0.75 * initial_error
                    and result["unresolved_fraction"] < 0.25]
            entry.update(easy_baselines=easy, **metrics)
            qualifies = not easy
            if hard:
                # 背景误差大也会触发“非 easy”。另核对两个终态均实测到超过半周期的可靠道。
                residual_skipping = [case for case, result in metrics.items() if result["cycle_skipped_fraction"] > 0.]
                qualifies = qualifies and len(residual_skipping) == len(CASES[:2])
                entry.update(initial_background_rmse_m_s=initial_error, easy_background_limit_m_s=0.75 * initial_error,
                             l2_with_residual_cycle_skipping=residual_skipping, double_skip_gate=qualifies)
            if qualifies:
                frozen_files = ("data.npz", "config.json", "dip_initial.pt", "initial_gate.json",
                                "initial_arrivals.npz", "l2_shift.npz")
                lock = dict(directory=directory.name, sha256={name: sha256(directory / name) for name in frozen_files})
                save_json(root / "baseline_status.json", dict(status="locked", candidates=entries))
                save_json(root / "baseline_lock.json", lock)
                print(f"已锁定 {directory.name} 的两组 L2 基线。", flush=True)
                return directory
        save_json(root / "baseline_status.json", dict(status="searching", candidates=entries))
    save_json(root / "baseline_status.json", dict(status="no_cycle_skipped_baseline", candidates=entries))
    raise RuntimeError("候选均未建立满足准入判据的 L2 跳周基线")


def check_ws_numerics():
    """用 float64 核对解析去偏散度、对称性和自动微分。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    loss_fn = Misfit_WS_dUOT(DT, **{**WS_CONFIG, "tolerance": 1e-10})
    epsilon, rho = loss_fn.epsilon, loss_fn.rho
    a_value, b_value = 0.13, 0.81
    a = torch.tensor([[a_value]], dtype=torch.float64)
    b = torch.tensor([[b_value]], dtype=torch.float64)

    def exact_cost(mass_a, mass_b):
        """同一个时间点上用最优总传输质量直接求 KL-UOT 目标。"""
        product = mass_a * mass_b
        plan = product ** ((rho + epsilon) / (2 * rho + epsilon))
        kl_a = plan * math.log(plan / mass_a) - plan + mass_a
        kl_b = plan * math.log(plan / mass_b) - plan + mass_b
        kl_product = plan * math.log(plan / product) - plan + product
        return rho * (kl_a + kl_b) + epsilon * kl_product

    expected = exact_cost(a_value, b_value) - 0.5 * (exact_cost(a_value, a_value) + exact_cost(b_value, b_value))
    expected += 0.5 * epsilon * (a_value - b_value) ** 2
    computed = loss_fn.divergence(a, b, torch.zeros_like(a)).item()
    if not math.isclose(computed, expected, rel_tol=1e-9, abs_tol=1e-11):
        raise RuntimeError(f"单时间点解析散度 {expected:.12g}，计算得到 {computed:.12g}")

    generator = torch.Generator().manual_seed(SEED)
    syn = torch.randn((1, 81, 2), generator=generator, dtype=torch.float64).requires_grad_()
    obs = torch.randn(syn.shape, generator=generator, dtype=syn.dtype)
    direction = torch.randn(syn.shape, generator=generator, dtype=syn.dtype)
    value = loss_fn.forward(syn, obs)
    value.backward()
    with torch.no_grad():
        symmetry_error = abs(float(loss_fn.forward(obs, syn) - value))
        identity_error = abs(float(loss_fn.forward(syn, syn)))
        h = 1e-4
        delta = loss_fn.forward(syn + h * direction, obs) - loss_fn.forward(syn - h * direction, obs)
        finite_difference = float(delta / (2 * h))
        autodiff = float((syn.grad * direction).sum())
    if value.item() <= 0 or identity_error > 1e-12 or symmetry_error > 1e-10:
        raise RuntimeError("散度正性、对称性或同一性检查失败")
    if not math.isclose(finite_difference, autodiff, abs_tol=1e-9, rel_tol=2e-3):
        raise RuntimeError(f"有限差分 {finite_difference:.12g}，自动微分 {autodiff:.12g}")
    zero = torch.zeros_like(syn, requires_grad=True)
    zero_loss = loss_fn.forward(zero, zero.detach())
    zero_loss.backward()
    if zero_loss.item() != 0. or not torch.isfinite(zero.grad).all():
        raise RuntimeError("全零道的代价或梯度不满足有限性")
    check_observation_cache(syn.detach(), obs)
    return dict(single_bin_error=abs(computed - expected), symmetry_error=symmetry_error,
                identity_error=identity_error, finite_difference=finite_difference, autodiff=autodiff,
                observation_cache_exact=True)


def ws_value_and_grad(loss_fn, syn, obs):
    """返回可独立比较的失配值和合成压力梯度，与原输入张量分离。"""
    input_syn = syn.detach().clone().requires_grad_()
    value = loss_fn.forward(input_syn, obs)
    gradient, = torch.autograd.grad(value, input_syn)
    return value.detach(), gradient


def check_observation_cache(syn, obs, ws_config=WS_CONFIG):
    """验证浮点一致性、换道或原地修改失效，以及观测梯度旁路。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    uncached = Misfit_WS_dUOT(DT, **ws_config)
    cached = Misfit_WS_dUOT(DT, **ws_config, cache_observed=True)
    observation = obs.clone()
    for step in range(4):
        if step == 1:
            observation = observation.clone()
        elif step == 2:
            observation[..., 0] += 0.5
        elif step == 3:
            observation = observation.flip(-1)
        reference = ws_value_and_grad(uncached, syn, observation)
        actual = ws_value_and_grad(cached, syn, observation)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert cached.last_iterations == uncached.last_iterations
        assert cached.last_residual == uncached.last_residual
    assert (cached.observation_cache_hits, cached.observation_cache_misses) == (1, 3)

    observation.requires_grad_()
    uncached_value = uncached.forward(syn, observation)
    uncached_gradient, = torch.autograd.grad(uncached_value, observation)
    cached_value = cached.forward(syn, observation)
    cached_gradient, = torch.autograd.grad(cached_value, observation)
    torch.testing.assert_close((cached_value, cached_gradient), (uncached_value, uncached_gradient), rtol=0, atol=0)
    assert (cached.observation_cache_hits, cached.observation_cache_misses) == (1, 3)


def check_trace_shift(directory, device, *, ws_config=WS_CONFIG, output_directory=None, local_span_s=None):
    """用冻结的代表道检查损失以及恢复时移的梯度方向。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    data, config = load_candidate(directory)
    initial_gate = json.loads((directory / "initial_gate.json").read_text())
    with np.load(directory / "l2_shift.npz") as archive:
        trace = torch.tensor(archive["trace"], dtype=torch.float64, device=device)
        delays = archive["delays_s"]
        l2_values = archive["loss"]
    if local_span_s is not None:
        # 精修检验脱跳周后的局部恢复方向，按压力采样间隔扫描时移。
        steps = round(local_span_s / DT)
        delays = np.arange(-steps, steps + 1) * DT
        l2_values = waveform_l2_curve(trace.cpu(), delays)
    delay_tensors = trace.new_tensor(delays)[:, None]
    syn = shift_trace(trace, delay_tensors).requires_grad_()
    obs = trace.expand_as(syn)
    loss_fn = Misfit_WS_dUOT(DT, **ws_config)
    trace_losses = loss_fn.trace_losses(syn[..., None], obs[..., None])[:, 0]
    trace_losses.sum().backward()

    # 将 dL/dp 投影到平移方向，区分梯度幅值与梯度能否减小相位差。
    h = DT / 4
    derivative = (shift_trace(trace, delay_tensors + h) - shift_trace(trace, delay_tensors - h)) / (2 * h)
    directional = (syn.grad * derivative).sum(dim=1).cpu().numpy()
    gradient_norm = syn.grad.norm(dim=1).cpu().numpy()
    ws_values = trace_losses.detach().cpu().numpy()
    finite = bool(np.isfinite(ws_values).all() and np.isfinite(syn.grad.cpu().numpy()).all())
    interval = (np.abs(delays) >= config["half_period_s"]) & (np.abs(delays) <= abs(initial_gate["initial_lag_s"]))
    tau_min = config["half_period_s"]
    tau_max = abs(initial_gate["initial_lag_s"])
    if local_span_s is not None:
        interval = delays != 0.
        tau_min, tau_max = DT, float(delays[-1])
    meaningful = gradient_norm >= 1e-4 * gradient_norm[delays != 0].max()
    restoring = (delays * directional > 0) & meaningful
    restoring_fraction = float(restoring[interval].mean()) if interval.any() else 0.
    minimum_delay = float(delays[ws_values.argmin()])
    nonzero_gradient = bool((gradient_norm[delays != 0] > 0).all())
    local_minima = (ws_values[1:-1] <= ws_values[:-2]) & (ws_values[1:-1] <= ws_values[2:])
    local_minima &= (ws_values[1:-1] < ws_values[:-2]) | (ws_values[1:-1] < ws_values[2:])
    result = dict(shot=initial_gate["shot"], receiver=initial_gate["receiver"],
                  source_x_m=float(data["source_x"][initial_gate["shot"]] * DX),
                  receiver_x_m=float(data["receiver_x"][initial_gate["receiver"]] * DX),
                  observed_initial_lag_ms=abs(initial_gate["initial_lag_s"]) * 1000,
                  sweep_span_ms=float(delays[-1]) * 1000,
                  half_period_ms=config["half_period_s"] * 1000,
                  minimum_delay_ms=minimum_delay * 1000, local_minima_ms=(delays[1:-1][local_minima] * 1000).tolist(),
                  finite=finite,
                  nonzero_gradient_outside_zero=nonzero_gradient, tested_delay_count=int(interval.sum()),
                  restoring_fraction=restoring_fraction, max_solver_iterations=loss_fn.last_iterations,
                  max_solver_residual_s2=loss_fn.last_residual)
    result["passed"] = finite and nonzero_gradient and abs(minimum_delay) <= DT and restoring_fraction >= 0.9
    output = directory if output_directory is None else output_directory
    save_npz(output / "trace_qc.npz", delays_s=delays, loss_l2=l2_values, loss_ws_duot=ws_values,
             gradient_norm=gradient_norm, time_shift_derivative=directional, restoring=restoring,
             tested_interval=interval)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    series = (l2_values, ws_values, gradient_norm, directional)
    labels = ("Native L2", "WS-dUOT", "‖dL/dp‖", "dL/dτ")
    for axis, values, label in zip(axes.flat, series, labels):
        axis.plot(delays * 1000, values)
        axis.axvline(0., color="0.3", linewidth=0.8)
        axis.axvspan(tau_min * 1000, tau_max * 1000, alpha=0.18, color="tab:green")
        axis.axvspan(-tau_max * 1000, -tau_min * 1000, alpha=0.18, color="tab:green")
        axis.set_ylabel(label)
    for axis in axes[1]:
        axis.set_xlabel("Delay (ms)")
    fig.suptitle(f"Shot {result['shot']}, receiver {result['receiver']}")
    fig.savefig(output / "trace_qc.png", dpi=170)
    plt.close(fig)
    return result


def smoke_update(directory, case, data, device, *, nabc=NABC):
    """做一次框架原生更新，核对速度 m/s 和待优化参数确实变化。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    loss_fn = Misfit_WS_dUOT(DT, **WS_CONFIG)
    fwi = make_fwi(directory, case, data, device, loss_fn, nabc=nabc)
    parameters = [parameter for parameter in fwi.model.parameters() if parameter.requires_grad]
    initial = [parameter.detach().clone() for parameter in parameters]
    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    fwi.forward(iteration=1, batch_size=len(SOURCE_X), checkpoint_segments=CHECKPOINT_SEGMENTS)
    if on_cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated(device) / 2 ** 20 if on_cuda else None
    max_parameter_step = max(float((current.detach() - previous).abs().max())
                             for current, previous in zip(parameters, initial))
    max_vp_step = float(np.abs(fwi.iter_vp[-1] - data["vp_init"]).max())
    for parameter in parameters:
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"{case} 冒烟测试出现非有限参数梯度")
    loss = float(fwi.iter_loss[-1])
    if not math.isfinite(loss) or not math.isfinite(max_vp_step) or min(max_vp_step, max_parameter_step) <= 0.:
        raise RuntimeError(f"{case} 冒烟测试未得到有限且非零的模型更新")
    return dict(loss=loss, max_parameter_step=max_parameter_step, max_vp_step_m_s=max_vp_step,
                seconds=elapsed, peak_mib=peak_mib, max_solver_iterations=loss_fn.last_iterations,
                max_solver_residual_s2=loss_fn.last_residual)


def run_trace_qc(root, device):
    """执行数值和单道验收，通过后检查两条反演入口。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    try:
        numerics = check_ws_numerics()
        result = check_trace_shift(directory, device)
        if config.get("baseline_profile") == "hard":
            result["passed"] = result["passed"] and len(result["local_minima_ms"]) == 1
    except RuntimeError as error:
        save_json(directory / "trace_qc.json", dict(passed=False, error=str(error)))
        raise
    result["numerics"] = numerics
    save_json(directory / "trace_qc.json", result)
    if not result["passed"]:
        raise RuntimeError(f"单道体检未通过，恢复方向合格率 {result['restoring_fraction']:.1%}，详情见 trace_qc.json")
    try:
        result["smoke_updates"] = {case: smoke_update(directory, case, data, device, nabc=config["nabc"])
                                   for case in CASES[2:]}
    except RuntimeError as error:
        result.update(passed=False, error=str(error))
        save_json(directory / "trace_qc.json", result)
        raise
    save_json(directory / "trace_qc.json", result)
    print(f"单道体检通过，恢复方向合格率 {result['restoring_fraction']:.1%}。", flush=True)


def run_ablation(root, device):
    """体检通过后，在两条反演路径只更换失配函数。"""
    directory = load_lock(root)
    qc = json.loads((directory / "trace_qc.json").read_text())
    if not qc.get("passed") or tuple(qc.get("smoke_updates", ())) != CASES[2:]:
        raise RuntimeError("WS-dUOT 单道体检与两条反演入口的更新验证均通过后才能运行消融")
    data, config = load_candidate(directory)
    hard = config.get("baseline_profile") == "hard"
    for case in CASES[2:]:
        # 硬基准只更换失配函数，沿用 L2 的观测、初模、孔径和参数化。
        ws_config = dict(WS_CONFIG, cache_observed=True) if hard else None
        case_dir = directory / case
        missing_state = (case_dir / "metrics.json").is_file() and not (case_dir / "model_state.pt").is_file()
        save_network = case.startswith("dip_") and (hard or not missing_state)
        output = None
        if hard and save_network and missing_state:
            # 历史终模不含网络参数，用同配置在独立目录重放并保留双方结果。
            output = root / "stage2" / "stage1_replay"
        run_case(directory, case, data, config, device, ws_config=ws_config,
                 output_directory=output, save_network=save_network)


def plot_velocity_comparison(path, vp_true, all_models, model_titles):
    """按统一速度、残差色标绘制 [深度, 距离] 剖面，空间单位 m，速度单位 m/s。"""
    fig, axes = plt.subplots(2, len(all_models), figsize=(3.15 * len(all_models), 5.4), layout="constrained")
    residual_scale = max(float(np.abs(vp - vp_true).max()) for vp in all_models)
    for column, (vp, title) in enumerate(zip(all_models, model_titles)):
        vp_image = axes[0, column].imshow(vp, extent=MODEL_EXTENT, vmin=VP_BOUND[0], vmax=VP_BOUND[1])
        residual_image = axes[1, column].imshow(vp - vp_true, extent=MODEL_EXTENT,
                                               vmin=-residual_scale, vmax=residual_scale, cmap="RdBu_r")
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel("Distance (m)")
    axes[0, 0].set_ylabel("Depth (m)")
    axes[1, 0].set_ylabel("Depth (m)")
    fig.colorbar(vp_image, ax=axes[0], label="Vp (m/s)", shrink=0.8)
    fig.colorbar(residual_image, ax=axes[1], label="Vp residual (m/s)", shrink=0.8)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_comparison(root, directory, data, config, cases):
    """用统一色标汇总模型、残差、代表炮集、到时和损失历程。"""
    with np.load(directory / "initial_arrivals.npz") as archive:
        initial_lags = archive["lags_s"]
        reliable = archive["reliable"]
    arrays = []
    for case in cases:
        with np.load(directory / case / "final.npz") as archive:
            arrays.append(dict(archive))
    labels = [CASE_LABELS[CASES.index(case)] for case in cases]
    if "dip_parameterization" in config:
        labels = [label.replace("DIP", config["dip_parameterization"]) for label in labels]
    all_models = [data["vp_true"], data["vp_init"]] + [arrays_case["vp"] for arrays_case in arrays]
    model_titles = ["True Vp", "Initial Vp"] + labels
    plot_velocity_comparison(root / "velocity_comparison.png", data["vp_true"], all_models, model_titles)

    initial_gate = json.loads((directory / "initial_gate.json").read_text())
    shot = initial_gate["shot"]
    gathers = [data["p_obs"][shot], data["p_init"][shot]] + [case["p_syn"][shot] for case in arrays]
    gather_titles = ["Observed", "Initial"] + labels
    scale = float(np.percentile(np.abs(gathers[0]), 98))
    half_receiver_spacing = (RECEIVER_X[1] - RECEIVER_X[0]) * DX / 2
    gather_extent = (RECEIVER_X[0] * DX - half_receiver_spacing,
                     RECEIVER_X[-1] * DX + half_receiver_spacing, data["t"][-1] + DT / 2, -DT / 2)
    fig, axes = plt.subplots(1, len(gathers), figsize=(3.1 * len(gathers), 4.5), sharey=True, layout="constrained")
    for axis, gather, title in zip(axes, gathers, gather_titles):
        image = axis.imshow(gather, extent=gather_extent, aspect="auto", vmin=-scale, vmax=scale, cmap="gray")
        axis.set(title=title, xlabel="Receiver x (m)")
    axes[0].set_ylabel("Time (s)")
    fig.colorbar(image, ax=axes, label="Scaled pressure", shrink=0.8)
    fig.suptitle(f"Pressure gather at source x = {SOURCE_X[shot] * DX:g} m")
    fig.savefig(root / "pressure_comparison.png", dpi=150)
    plt.close(fig)

    lag_series = [initial_lags] + [np.where(case["scores"] >= 0.8, case["lags_s"], np.nan) for case in arrays]
    offsets = np.abs(SOURCE_X[:, None] - RECEIVER_X[None, :]) * DX
    fig, axes = plt.subplots(1, len(lag_series), figsize=(3.2 * len(lag_series), 3.6), sharey=True, layout="constrained")
    for axis, lags, title in zip(axes, lag_series, ["Initial"] + labels):
        axis.scatter(offsets[reliable], lags[reliable] * 1000, s=10, alpha=0.65)
        for sign in (-1, 1):
            axis.axhline(sign * config["half_period_s"] * 1000, linestyle="--", color="0.4")
        axis.set(title=title, xlabel="Offset (m)")
    axes[0].set_ylabel("First-arrival lag (ms)")
    fig.savefig(root / "arrival_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(cases), figsize=(3.25 * len(cases), 6), squeeze=False, layout="constrained")
    for column, (case, label) in enumerate(zip(cases, labels)):
        with np.load(directory / case / "history.npz") as archive:
            update = archive["update"]
            axes[0, column].plot(update, archive["loss_before_update"])
            background = [model_metrics(vp, data["vp_true"])["background_rmse_m_s"] for vp in archive["vp_m_s"]]
        axes[1, column].plot(update, background)
        axes[0, column].set(title=label, ylabel="Native loss")
        axes[1, column].set(xlabel="Completed updates", ylabel="Background RMSE (m/s)")
    fig.savefig(root / "inversion_history.png", dpi=150)
    plt.close(fig)


def run_report(root):
    """生成已完成阶段的图表，并按预设阈值报告可得出的结论。"""
    baseline_status = json.loads((root / "baseline_status.json").read_text())
    report = dict(baseline=baseline_status["status"], complete=False)
    if baseline_status["status"] != "locked":
        report["candidates"] = baseline_status["candidates"]
        save_json(root / "summary.json", report)
        return
    directory = load_lock(root)
    data, config = load_candidate(directory)
    initial_error = model_metrics(data["vp_init"], data["vp_true"])
    metrics = {}
    for case in CASES:
        path = directory / case / "metrics.json"
        if path.exists():
            metrics[case] = json.loads(path.read_text())
    qc_path = directory / "trace_qc.json"
    qc = json.loads(qc_path.read_text()) if qc_path.exists() else None
    report.update(candidate=config["candidate"], cutoff_hz=config["cutoff_hz"], initial=initial_error,
                  trace_qc=qc, cases=metrics, complete=len(metrics) == len(CASES))
    if config.get("baseline_profile") == "hard":
        report.update(acquisition={key: config[key] for key in ("min_offset_m", "active_traces", "total_traces",
                                                               "deep_vp_bias_m_s", "dip_parameterization", "nabc")},
                      candidates=baseline_status["candidates"], ws_duot=WS_CONFIG)
    if report["complete"]:
        grid_l2, dip_l2, grid_ws, dip_ws = (metrics[case] for case in CASES)
        error_key = "background_rmse_m_s"
        stripe_limit = 0.01 * dip_ws["stripe_reference_m_s"]
        grid_has_stripes = grid_ws["stripe_rms_m_s"] >= stripe_limit
        lower_than_initial = dip_ws[error_key] <= 0.8 * initial_error[error_key]
        lower_than_dip_l2 = dip_ws[error_key] <= 0.8 * dip_l2[error_key]
        low_stripe_rms = dip_ws["stripe_rms_m_s"] < stripe_limit
        report.update(passes_core_threshold=bool(lower_than_initial and lower_than_dip_l2 and low_stripe_rms),
                      dip_ws_background_gain_vs_initial=1 - dip_ws[error_key] / initial_error[error_key],
                      dip_ws_background_gain_vs_dip_l2=1 - dip_ws[error_key] / dip_l2[error_key],
                      grid_ws_background_gain_m_s=grid_l2[error_key] - grid_ws[error_key],
                      stripe_limit_m_s=stripe_limit, grid_has_stripes=grid_has_stripes,
                      stripe_suppression_supported=(dip_ws["stripe_rms_m_s"] <= 0.8 * grid_ws["stripe_rms_m_s"])
                      if grid_has_stripes else None)
    if metrics:
        plot_comparison(root, directory, data, config, tuple(metrics))
    save_json(root / "summary.json", report)
    print(f"实验汇总已写入 {root / 'summary.json'}。", flush=True)


def loss_tail(path):
    """读取反演更新前的原始失配历程，统计尾段变化及上升次数。"""
    with np.load(path / "history.npz") as archive:
        loss = archive["loss_before_update"]
    tail = loss[-25:]
    return dict(updates=len(loss), first=float(loss[0]), last=float(loss[-1]),
                tail_first=float(tail[0]), tail_increases=int(np.sum(np.diff(tail) > 0)),
                total_increases=int(np.sum(np.diff(loss) > 0)),
                tail_relative_reduction=float(1 - tail[-1] / tail[0]) if tail[0] else None)


def first_step_diagnostic(fwi, rates, data):
    """测量压力、速度和网络梯度，以及各候选 Adam 首步产生的速度增量 m/s。"""
    model = fwi.model
    optimizer = fwi.optimizer[0] if isinstance(fwi.optimizer, list) else fwi.optimizer
    optimizer.zero_grad()
    wavefield = fwi.propagator.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)
    syn = wavefield["p"]
    syn.retain_grad()
    vp = model.vp
    vp.retain_grad()
    # 与实际反演一致，先应用数据掩码再计算失配，防止被切除的近偏移道影响首步标定。
    syn_masked = syn if fwi.data_masks is None else syn * fwi.data_masks
    loss = fwi.calculate_loss(syn_masked, fwi.obs_p, False, fwi.loss_fn)
    loss.backward()
    pressure_grad = syn.grad.detach()
    velocity_grad = vp.grad.detach().cpu().numpy().copy()
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    theta_norm_sq = 0.
    backbone_norm_sq = 0.
    with torch.no_grad():
        for name, parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            norm_sq = float(gradient.double().square().sum())
            theta_norm_sq += norm_sq
            if "outc." not in name and "CNN_out." not in name:
                backbone_norm_sq += norm_sq
        snapshots = [parameter.clone() for _, parameter in parameters]
        steps = []
        for rate in rates:
            # 每个候选学习率从相同的参数和空 Adam 状态出发，复用同一次全炮反传。
            for (_, parameter), snapshot in zip(parameters, snapshots):
                parameter.copy_(snapshot)
            optimizer.state.clear()
            optimizer.param_groups[0]["lr"] = rate
            optimizer.step()
            model.forward()
            vp_updated = model.get_model("vp")
            delta_vp = vp_updated - data["vp_init"]
            bound_hit = (vp_updated <= VP_BOUND[0]) | (vp_updated >= VP_BOUND[1])
            steps.append(dict(learning_rate=rate, vp_step_rms_m_s=rms(delta_vp),
                              interior_step_rms_m_s=rms(delta_vp[4:-4, 8:-8]),
                              vp_step_max_m_s=float(np.abs(delta_vp).max()),
                              bound_hit_fraction=float(bound_hit.mean())))
    velocity_norm = float(np.linalg.norm(velocity_grad.astype(np.float64)))
    shallow_share = float(np.linalg.norm(velocity_grad[:4].astype(np.float64)) / velocity_norm) if velocity_norm else 0.
    result = dict(initial_loss=float(loss.item()), pressure_gradient_norm=float(pressure_grad.norm()),
                  vp_gradient_norm=velocity_norm, shallow_vp_gradient_norm_share=shallow_share,
                  vp_gradient_rms_by_depth=[rms(velocity_grad[a:b]) for a, b in DEPTH_BANDS],
                  trainable_parameter_gradient_norm=math.sqrt(theta_norm_sq),
                  backbone_gradient_norm=math.sqrt(backbone_norm_sq), adam_first_steps=steps)
    return result, velocity_grad


def run_diagnostics(root, device):
    """对比冻结 U-Net 的两种失配，并为零中心 CNN 标定共同学习率。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    directory = load_lock(root)
    output = root / "followup"
    output.mkdir(exist_ok=True)
    if (output / "diagnostics.json").is_file():
        print(f"读取既有诊断 {output / 'diagnostics.json'}。", flush=True)
        return
    data, _ = load_candidate(directory)
    result = dict(depth_bands_m=[[a * DZ, b * DZ] for a, b in DEPTH_BANDS],
                  legacy_unet_output_tanh_enabled=False, legacy_unet_pretrained=False,
                  original_loss_tail={case: loss_tail(directory / case) for case in ("dip_l2", "dip_ws_duot")})
    gradients = {}
    for case in ("dip_l2", "dip_ws_duot", "dip_cnn_ws_duot", "grid_ws_duot"):
        loss_fn = Misfit_waveform_L2(dt=DT) if case.endswith("_l2") else Misfit_WS_dUOT(DT, **WS_CONFIG)
        network = None
        if case.startswith("dip_cnn_"):
            network = make_centered_cnn(device)
            rates = (3e-5, 1e-4, 3e-4, 1e-3)
        elif case.startswith("dip_"):
            rates = (1e-4, 1e-3)
        else:
            rates = (10.,)
        fwi = make_fwi(directory, case, data, device, loss_fn, network=network)
        result[case], gradients[case] = first_step_diagnostic(fwi, rates, data)
        if case.startswith("dip_cnn_") and result[case]["backbone_gradient_norm"] <= 0:
            raise RuntimeError("零中心 CNN 的首轮骨干梯度为零")

    candidates = result["dip_cnn_ws_duot"]["adam_first_steps"]
    chosen = min(candidates, key=lambda step: abs(step["interior_step_rms_m_s"] - 3.5))
    result["cnn_learning_rate"] = chosen["learning_rate"]
    result["cnn_first_interior_step_rms_m_s"] = chosen["interior_step_rms_m_s"]
    save_npz(output / "gradient_fields.npz", **gradients)
    save_json(output / "diagnostics.json", result)
    print(f"梯度诊断完成，CNN 学习率 {chosen['learning_rate']:.3g}，"
          f"内部速度首步 RMS {chosen['interior_step_rms_m_s']:.2f} m/s。", flush=True)


def run_followup(root, case, device):
    """运行一组独立补测，保存至 followup 并沿用冻结数据。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    output = root / "followup"
    output.mkdir(exist_ok=True)
    if "_weighted_" in case:
        historical = output / case / "metrics.json"
        if not historical.is_file():
            raise RuntimeError("该加权组只用于读取历史对照")
        return json.loads(historical.read_text())
    iterations = 100
    learning_rate = None
    network = None
    if case in ("dip_unet_high_lr_l2", "dip_unet_high_lr_ws_duot"):
        learning_rate = 1e-3
    elif case == "dip_unet_long_ws_duot":
        iterations = 300
    elif case == "grid_refine_l2":
        with np.load(directory / "grid_ws_duot" / "final.npz") as previous:
            data["vp_init"] = previous["vp"]
        iterations = 75
    elif case == "dip_cnn_ws_duot":
        diagnostics = json.loads((output / "diagnostics.json").read_text())
        learning_rate = diagnostics["cnn_learning_rate"]
        network = make_centered_cnn(device)
    return run_case(directory, case, data, config, device, iterations=iterations, output_directory=output,
                    learning_rate=learning_rate, network=network)


def run_followup_report(root):
    """汇总原始对照和补测结果，绘制共同背景误差与 DIP 的 WS-dUOT 轨迹。"""
    directory = load_lock(root)
    output = root / "followup"
    output.mkdir(exist_ok=True)
    data, _ = load_candidate(directory)
    report = dict(original={}, followup={})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name, candidates, result_dir in (("original", CASES, directory), ("followup", FOLLOWUP_CASES, output)):
        for case in candidates:
            case_dir = result_dir / case
            metrics_path = case_dir / "metrics.json"
            if not metrics_path.exists():
                continue
            metrics = json.loads(metrics_path.read_text())
            metrics["native_loss_tail"] = loss_tail(case_dir)
            with np.load(case_dir / "history.npz") as archive:
                vp = archive["vp_m_s"]
                total_update = vp[-1] - data["vp_init"]
                metrics["mean_update_m_s_by_depth"] = [float(total_update[a:b].mean()) for a, b in DEPTH_BANDS]
                metrics["final_bound_hit_fraction"] = float(
                    ((vp[-1] <= VP_BOUND[0]) | (vp[-1] >= VP_BOUND[1])).mean()
                )
                metrics["stripe_rms_sigma_x_75m_m_s"] = model_metrics(
                    vp[-1], data["vp_true"], stripe_sigma_x=6)["stripe_rms_m_s"]
                background = [model_metrics(model, data["vp_true"])["background_rmse_m_s"] for model in vp]
                best = int(np.argmin(background))
                metrics["minimum_background_rmse_m_s"] = background[best]
                metrics["minimum_background_rmse_update"] = int(archive["update"][best])
                offset = 100 if case == "grid_refine_l2" else 0
                axes[0].plot(archive["update"] + offset, background, label=case)
                if case.startswith("dip_") and case.endswith("ws_duot"):
                    axes[1].plot(archive["update"], archive["loss_before_update"], label=case)
            report[name][case] = metrics
    report["complete"] = len(report["followup"]) == len(FOLLOWUP_CASES)
    axes[0].set(xlabel="Updates", ylabel="Background RMSE (m/s)")
    axes[1].set(xlabel="Updates", ylabel="Native WS-dUOT loss")
    for axis in axes:
        axis.legend(fontsize=7)
    fig.savefig(output / "followup_history.png", dpi=160)
    plt.close(fig)
    save_json(output / "summary.json", report)
    print(f"补测汇总已写入 {output / 'summary.json'}。", flush=True)


def run_depth_qc(root, device):
    """用分深度替换的 Grid 模型正演，检验首波时差对浅层速度的依赖。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    output = root / "followup"
    output.mkdir(exist_ok=True)
    with np.load(directory / "initial_arrivals.npz") as archive:
        reliable = archive["reliable"]
    with np.load(directory / "grid_l2" / "final.npz") as archive:
        vp_l2 = archive["vp"]
        p_l2 = archive["p_syn"]
    with np.load(directory / "grid_ws_duot" / "final.npz") as archive:
        vp_ws = archive["vp"]
        p_ws = archive["p_syn"]
    vp_init = data["vp_init"]
    references = (("initial", vp_init, data["p_init"]), ("grid_l2", vp_l2, p_l2),
                  ("grid_ws_duot", vp_ws, p_ws))
    report = dict(reliable_traces=int(reliable.sum()), references={}, substitutions={})
    for name, vp, pressure in references:
        metrics, _, _ = evaluate_case(vp, pressure, data, config, reliable)
        delta_vp = vp - vp_init
        metrics["mean_update_m_s_by_depth"] = [float(delta_vp[a:b].mean()) for a, b in DEPTH_BANDS]
        report["references"][name] = metrics
    report["depth_bands_m"] = [[a * DZ, b * DZ] for a, b in DEPTH_BANDS]
    report["true_minus_initial_m_s_by_depth"] = [float((data["vp_true"] - vp_init)[a:b].mean())
                                                  for a, b in DEPTH_BANDS]

    survey = make_survey(data["source_wavelet"])
    # 双向替换同一深度窗口，分别检验仅保留浅层更新和撤销浅层更新。
    for rows in (4, 8, 14):
        trials = {}
        for name, upper, lower in (("shallow_l2_only", vp_l2, vp_init), ("deep_l2_only", vp_init, vp_l2)):
            vp = lower.copy()
            vp[:rows] = upper[:rows]
            pressure = forward_pressure(vp, data["rho"], survey, device)
            metrics, _, _ = evaluate_case(vp, pressure, data, config, reliable)
            trials[name] = metrics
        report["substitutions"][str(rows * DZ)] = trials
    save_json(output / "depth_qc.json", report)
    print(f"浅层替换诊断已写入 {output / 'depth_qc.json'}。", flush=True)


def benchmark_ws_cache(data, device, ws_config):
    """比较同一炮集的纯失配与压力反传耗时，首轮热身计时单独保存。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    p_obs = torch.as_tensor(data["p_obs"], device=device)
    p_init = torch.as_tensor(data["p_init"], device=device)
    on_cuda = torch.device(device).type == "cuda"
    timings = []
    outputs = []
    with torch.backends.cudnn.flags(deterministic=True):
        for use_cache in (False, True):
            solver = Misfit_WS_dUOT(DT, **ws_config, cache_observed=use_cache)
            elapsed = []
            for _ in range(4):
                # 原生反演的炮索引操作每轮返回一个独立的观测张量。
                observation = p_obs.clone()
                if on_cuda:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                result = ws_value_and_grad(solver, p_init, observation)
                if on_cuda:
                    torch.cuda.synchronize(device)
                elapsed.append(time.perf_counter() - start)
            timings.append(elapsed)
            outputs.append(result)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert (solver.observation_cache_hits, solver.observation_cache_misses) == (3, 1)
    without_cache, with_cache = (float(np.median(t[1:])) for t in timings)
    return dict(uncached_median_seconds=without_cache, cached_median_seconds=with_cache,
                cached_first_seconds=timings[1][0], relative_time_reduction=1 - with_cache / without_cache,
                exact=True)


def run_phase3_qc(root, device):
    """先验证缓存等价性和细尺度代表道的时移曲线，再允许细尺度反演。"""
    directory = load_lock(root)
    output = root / "phase3"
    output.mkdir(exist_ok=True)
    numerics = check_ws_numerics()
    fine = check_trace_shift(directory, device, ws_config=WS_FINE_CONFIG, output_directory=output)
    fine["passed"] = fine["passed"] and len(fine["local_minima_ms"]) == 1
    qc = dict(numerics=numerics, fine_trace=fine, fine_config=WS_FINE_CONFIG, device=device)
    save_json(output / "qc.json", qc)
    if not fine["passed"]:
        raise RuntimeError("细尺度代表道未达到单极小值与梯度恢复方向判据")
    data, _ = load_candidate(directory)
    qc["cache_benchmark"] = {name: benchmark_ws_cache(data, device, cfg)
                             for name, cfg in (("coarse", WS_CONFIG), ("fine", WS_FINE_CONFIG))}
    save_json(output / "qc.json", qc)
    print(f"观测缓存与细尺度单道体检通过，详见 {output / 'qc.json'}。", flush=True)


def run_phase3(root, case, device):
    """执行第三阶段同初模对照或从统一模型检查点接续精修。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    output = root / "phase3"
    case_output = output / case
    case_output.mkdir(parents=True, exist_ok=True)
    metrics_path = case_output / "metrics.json"
    if metrics_path.is_file() and (not case.startswith("dip_") or (case_output / "model_state.pt").is_file()):
        return json.loads(metrics_path.read_text())
    network = None
    expected_vp = None
    source_case = "initial"
    iterations = 100
    learning_rate = 3e-5 if case in (CNN_REPLAY, "dip_cnn_l2") else 1e-4
    if case.endswith("ws_fine"):
        qc = json.loads((output / "qc.json").read_text())
        if not qc["fine_trace"]["passed"] or "cache_benchmark" not in qc:
            raise RuntimeError("执行细尺度精修前须通过单道和缓存一致性体检")
    ws_config = dict(WS_FINE_CONFIG if case.endswith("ws_fine") else WS_CONFIG, cache_observed=True)
    if case == "grid_refine_ws_fine":
        iterations, learning_rate = 75, 5.
        source_case = "grid_ws_duot"
        with np.load(directory / source_case / "final.npz") as archive:
            data["vp_init"] = archive["vp"]
    elif case.startswith("dip_cnn_refine_"):
        iterations, learning_rate = 75, 1.5e-5
        source_case = CNN_REPLAY
        warm_start = output / source_case / "model_state.pt"
        if not warm_start.is_file():
            raise RuntimeError("CNN 精修需要先运行 dip_cnn_restore_ws_duot 恢复权重")
        checkpoint = torch.load(warm_start, map_location=device, weights_only=True)
        if checkpoint["reference_vp_sha256"] != hashlib.sha256(data["vp_init"].tobytes()).hexdigest():
            raise RuntimeError("CNN 检查点与冻结初模不匹配")
        network = make_centered_cnn(device)
        network.load_state_dict(checkpoint["model"])
        network.backbone.random_latent_vector = checkpoint["latent"]
        with np.load(output / source_case / "final.npz") as archive:
            expected_vp = archive["vp"]
    else:
        network = make_centered_cnn(device)

    solver = ws_config if case.endswith(("ws_duot", "ws_fine")) else None
    recipe = dict(iterations=iterations, learning_rate=learning_rate, start=source_case,
                  ws_duot=solver, optimizer="fresh Adam", batch_size=len(SOURCE_X))
    save_json(case_output / "recipe.json", recipe)
    return run_case(directory, case, data, config, device, iterations=iterations, output_directory=output,
                    learning_rate=learning_rate, network=network, expected_vp=expected_vp, ws_config=solver,
                    save_network=network is not None)


def plot_phase3_velocity(path, pairs, models, vp_true):
    """对各参数化的 L2、WS-dUOT 终模绘制统一色标的速度和有符号误差。"""
    fig, axes = plt.subplots(len(pairs), 4, figsize=(12, 2.65 * len(pairs)), squeeze=False, layout="constrained")
    residual_limit = 0.
    for _, l2_case, ws_case in pairs:
        residual_limit = max(residual_limit, np.abs(models[l2_case] - vp_true).max(),
                             np.abs(models[ws_case] - vp_true).max())
    for row, (label, l2_case, ws_case) in enumerate(pairs):
        for column, case in enumerate((l2_case, ws_case)):
            vp = models[case]
            vp_image = axes[row, column].imshow(vp, extent=MODEL_EXTENT, vmin=VP_BOUND[0], vmax=VP_BOUND[1])
            error_image = axes[row, column + 2].imshow(vp - vp_true, extent=MODEL_EXTENT, cmap="RdBu_r",
                                                       vmin=-residual_limit, vmax=residual_limit)
        axes[row, 0].set_ylabel(f"{label}\nDepth (m)")
    for axis, title in zip(axes[0], ("L2 Vp", "WS-dUOT Vp", "L2 Vp residual", "WS-dUOT Vp residual")):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("Distance (m)")
    fig.colorbar(vp_image, ax=axes[:, :2], label="Vp (m/s)", shrink=0.85)
    fig.colorbar(error_image, ax=axes[:, 2:], label="Vp residual (m/s)", shrink=0.85)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_phase3_report(root):
    """汇总同条件 2×2、步长对齐和接续精修，并重算历史终模的新增指标。"""
    directory = load_lock(root)
    output = root / "phase3"
    output.mkdir(exist_ok=True)
    data, _ = load_candidate(directory)
    truth = data["vp_true"]
    baseline = root / "followup"
    pairs = (("Grid", "grid_l2", "grid_ws_duot"),
             ("U-Net 1e-3", "dip_unet_high_lr_l2", "dip_unet_high_lr_ws_duot"),
             ("ZeroInit-CNN 3e-5", "dip_cnn_l2", "dip_cnn_ws_duot"),
             ("ZeroInit-CNN 1e-4", "dip_cnn_lr1e4_l2", "dip_cnn_lr1e4_ws_duot"))
    observed_cases = {case: directory for case in ("grid_l2", "grid_ws_duot")}
    for case in ("dip_unet_high_lr_l2", "dip_unet_high_lr_ws_duot", "dip_cnn_ws_duot", "grid_refine_l2"):
        observed_cases[case] = baseline
    observed_cases.update({case: output for case in PHASE3_CASES + (CNN_REPLAY,)})
    metrics = {}
    models = {}
    for case, folder in observed_cases.items():
        case_dir = folder / case
        if not (case_dir / "metrics.json").is_file():
            continue
        with np.load(case_dir / "final.npz") as archive:
            models[case] = archive["vp"]
        metrics[case] = json.loads((case_dir / "metrics.json").read_text())
        metrics[case].update(model_metrics(models[case], truth))
    complete_pairs = [(label, l2, ws) for label, l2, ws in pairs if l2 in metrics and ws in metrics]
    initial = model_metrics(data["vp_init"], truth)
    true_contrast = model_metrics(truth, truth)["anomaly_contrast_m_s"]
    background_key = "background_rmse_m_s"
    pair_changes = {}
    for label, l2, ws in complete_pairs:
        l2_rmse = metrics[l2][background_key]
        ws_rmse = metrics[ws][background_key]
        stripe_limit = 0.01 * metrics[ws]["stripe_reference_m_s"]
        gain = l2_rmse - ws_rmse
        pair_changes[label] = dict(background_gain_m_s=gain, background_gain_fraction=gain / l2_rmse,
                                   passes_core_threshold=(ws_rmse <= 0.8 * l2_rmse and
                                                          ws_rmse <= 0.8 * initial[background_key] and
                                                          metrics[ws]["stripe_rms_m_s"] < stripe_limit))
    report = dict(complete=all(case in metrics for case in PHASE3_CASES + (CNN_REPLAY,)),
                  true_anomaly_contrast_m_s=true_contrast, initial=initial, cases=metrics, pairs=pair_changes)
    if "ZeroInit-CNN 3e-5" in pair_changes:
        report["cnn_minus_grid_background_gain_m_s"] = (pair_changes["ZeroInit-CNN 3e-5"]["background_gain_m_s"] -
                                                      pair_changes["Grid"]["background_gain_m_s"])
    if CNN_REPLAY in metrics:
        difference = models[CNN_REPLAY] - models["dip_cnn_ws_duot"]
        report["replay_vs_historical_vp_rms_m_s"] = rms(difference)
    refinements = {}
    for case, start in (("grid_refine_l2", "grid_ws_duot"), ("grid_refine_ws_fine", "grid_ws_duot"),
                        ("dip_cnn_refine_ws_fine", CNN_REPLAY), ("dip_cnn_refine_l2", CNN_REPLAY)):
        if case in metrics and start in metrics:
            final, first = metrics[case], metrics[start]
            lag = final["median_abs_lag_ms"]
            contrast_change = (abs(final["anomaly_contrast_m_s"] - true_contrast) -
                               abs(first["anomaly_contrast_m_s"] - true_contrast))
            refinements[case] = dict(start=start, background_rmse_change_m_s=final[background_key] - first[background_key],
                                     anomaly_contrast_error_change_m_s=contrast_change,
                                     first_arrival_below_5ms=lag is not None and lag < 5.)
    report["refinements"] = refinements
    save_json(output / "summary.json", report)

    lines = ["# 第三阶段指标", "", "速度、异常体对比度、条带与采集脚印均以 m/s 计。首波时差以 ms 计。",
             "", "| 参数化或精修 | 失配 | 背景 RMSE | 异常体对比度 | 条带 RMS | 采集脚印 RMS | 首波时差 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    rows = []
    for label, l2, ws in complete_pairs:
        rows.extend(((label, "L2", l2), (label, "WS-dUOT", ws)))
    for case in refinements:
        rows.append((case, "细尺度 WS-dUOT" if case.endswith("ws_fine") else "L2", case))
    for label, method, case in rows:
        values = metrics[case]
        lag = values["median_abs_lag_ms"]
        lag_text = "—" if lag is None else f"{lag:.1f}"
        lines.append(f"| {label} | {method} | {values[background_key]:.1f} | {values['anomaly_contrast_m_s']:.1f} | "
                     f"{values['stripe_rms_m_s']:.1f} | {values['footprint_rms_m_s']:.1f} | {lag_text} |")
    (output / "metrics_table.md").write_text("\n".join(lines) + "\n")
    if complete_pairs:
        plot_phase3_velocity(output / "velocity_residual_comparison.png", complete_pairs, models, truth)
    print(f"第三阶段汇总已写入 {output / 'summary.json'}。", flush=True)


def check_ws_balance_numerics(ws_config):
    """检查指定配置在无量纲压力上的浮点等价性和方向导数。"""
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    generator = torch.Generator().manual_seed(SEED)
    syn = torch.randn((2, 81, 2), generator=generator, dtype=torch.float64)
    obs = torch.randn(syn.shape, generator=generator, dtype=syn.dtype)
    obs[..., 1] *= 0.3
    if ws_config.get("trace_normalize"):
        obs[0, :, 1] = 0.
    direction = torch.randn(syn.shape, generator=generator, dtype=syn.dtype)
    config = dict(ws_config, tolerance=1e-10, max_iter=2048)
    solver = Misfit_WS_dUOT(DT, **config)
    value, gradient = ws_value_and_grad(solver, syn, obs)
    h = 1e-4
    with torch.no_grad():
        delta = solver.forward(syn + h * direction, obs) - solver.forward(syn - h * direction, obs)
        finite_difference = float(delta / (2 * h))
        autodiff = float((gradient * direction).sum())
        assert solver.forward(obs, obs).item() == 0.
        assert value.item() > 0.
        # 独立构造固定增益与观测质量权重，核对加权平均的前向值。
        unweighted = Misfit_WS_dUOT(DT, **dict(config, trace_normalize=False, time_gain_power=0.))
        t_s = torch.arange(1, syn.shape[1] + 1, dtype=syn.dtype) * DT
        if solver.time_gain_cap_s is not None:
            t_s = t_s.clamp_max(solver.time_gain_cap_s)
        gain = t_s[None, :, None].pow(solver.time_gain_power)
        values = unweighted.trace_losses(syn * gain, obs * gain).flatten()
        if solver.trace_normalize:
            observed_scattering, _ = unweighted.scattering_weights(obs * gain)
            inverse_mass = 1. / (observed_scattering.sum(dim=(1, 2)) + solver.amplitude_floor)
            active = obs.abs().amax(dim=1).flatten() > 0.
            values = (values[active] * inverse_mass[active]) / inverse_mass[active].sum()
            assert solver.trace_losses(syn, obs)[0, 1].item() == 0.
            assert torch.count_nonzero(gradient[0, :, 1]).item() == 0
        torch.testing.assert_close(value, values.sum(), rtol=1e-14, atol=0)
    if not math.isclose(finite_difference, autodiff, abs_tol=1e-9, rel_tol=2e-3):
        raise RuntimeError(f"有限差分 {finite_difference:.12g}，自动微分 {autodiff:.12g}")
    zero = torch.zeros_like(syn)
    zero_value, zero_gradient = ws_value_and_grad(solver, syn if solver.trace_normalize else zero, zero)
    assert zero_value.item() == 0. and torch.count_nonzero(zero_gradient).item() == 0
    check_observation_cache(syn.float(), obs.float(), ws_config)
    return dict(finite_difference=finite_difference, autodiff=autodiff,
                forward_formula_verified=True, observation_cache_exact=True,
                muted_trace_zero_loss_and_gradient=solver.trace_normalize)


def run_phase4_qc(root, device):
    """在反演前检查两尺度的三套失配配置及代表道时移曲线。"""
    directory = load_lock(root)
    output = root / "phase4"
    output.mkdir(exist_ok=True)
    qc = dict(passed=False, device=device, data_sha256=sha256(directory / "data.npz"),
              original_numerics=check_ws_numerics(), cases={})
    for case, settings in PHASE4_CASES.items():
        qc["cases"][case] = {}
        for scale, base in (("coarse", WS_CONFIG), ("fine", WS_FINE_CONFIG)):
            config = dict(base, **settings)
            folder = output / "trace_qc" / case / scale
            folder.mkdir(parents=True, exist_ok=True)
            numerics = check_ws_balance_numerics(config)
            trace = check_trace_shift(directory, device, ws_config=config, output_directory=folder)
            trace["passed"] = trace["passed"] and len(trace["local_minima_ms"]) == 1
            qc["cases"][case][scale] = dict(config=config, numerics=numerics, trace=trace)
            save_json(output / "qc.json", qc)
    qc["passed"] = all(entry["trace"]["passed"] for case in qc["cases"].values() for entry in case.values())
    save_json(output / "qc.json", qc)
    if not qc["passed"]:
        raise RuntimeError(f"粗细尺度单道体检失败，详见 {output / 'qc.json'}")
    print(f"粗细尺度的三套失配均通过数值、缓存与单道体检。{output / 'qc.json'}", flush=True)


def run_phase4(root, device):
    """复用冻结候选和同一 CNN 初值，运行三套各 100 轮的失配对照。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    output = root / "phase4"
    qc = json.loads((output / "qc.json").read_text())
    if not qc["passed"] or qc["data_sha256"] != sha256(directory / "data.npz"):
        raise RuntimeError("Phase 4 的冻结数据与数值体检不匹配")
    for case, settings in PHASE4_CASES.items():
        coarse = dict(WS_CONFIG, **settings)
        fine = dict(WS_FINE_CONFIG, **settings)
        for scale, solver_config in (("coarse", coarse), ("fine", fine)):
            if qc["cases"][case][scale]["config"] != json.loads(json.dumps(solver_config)):
                raise RuntimeError(f"{case} {scale} 的设置与数值体检不匹配")
        case_output = output / case
        case_output.mkdir(exist_ok=True)
        coarse["cache_observed"] = fine["cache_observed"] = True
        recipe = dict(iterations=ITERATIONS, initial_vp=directory.name, seed=SEED,
                      data_sha256=qc["data_sha256"], optimizer="Adam carried through switch",
                      scheduler_step=50, scheduler_gamma=0.75,
                      stages=[dict(updates=[1, PHASE4_SWITCH], initial_learning_rate=PHASE4_COARSE_LR, ws=coarse),
                              dict(updates=[PHASE4_SWITCH + 1, ITERATIONS], initial_learning_rate=PHASE4_FINE_LR, ws=fine)])
        recipe_path = case_output / "recipe.json"
        if recipe_path.exists() and json.loads(recipe_path.read_text()) != json.loads(json.dumps(recipe)):
            raise RuntimeError(f"已记录的实验配置与当前运行不匹配：{recipe_path}")
        save_json(recipe_path, recipe)
        run_case(directory, case, data, config, device, output_directory=output,
                 learning_rate=PHASE4_COARSE_LR, network=make_centered_cnn(device),
                 ws_config=coarse, save_network=True, ws_transition=(PHASE4_SWITCH, PHASE4_FINE_LR, fine))
    run_phase4_report(root)


def run_phase4_report(root):
    """以相同轮数比较历史定尺度与新增调度，重算内部宿主异常对比度。"""
    directory = load_lock(root)
    data, _ = load_candidate(directory)
    truth = data["vp_true"]
    output = root / "phase4"
    references = ("dip_cnn_lr1e4_l2", "dip_cnn_lr1e4_ws_duot")
    labels = ("L2", "Fixed coarse WS-dUOT", "Multiscale", "Multiscale + trace",
              "Multiscale + trace + time gain")
    cases = {}
    models = {}
    initial = model_metrics(data["vp_init"], truth)
    fig, (loss_axis, rmse_axis) = plt.subplots(2, 1, sharex=True, figsize=(9, 7), layout="constrained")
    for label, case in zip(labels, references + tuple(PHASE4_CASES)):
        folder = (root / "phase3" if case in references else output) / case
        if not (folder / "metrics.json").exists():
            continue
        with np.load(folder / "final.npz") as archive:
            models[case] = archive["vp"]
        metrics = json.loads((folder / "metrics.json").read_text())
        metrics.update(model_metrics(models[case], truth))
        with np.load(folder / "history.npz") as history:
            updates = history["update"]
            if not np.array_equal(updates, np.arange(1, ITERATIONS + 1)):
                raise RuntimeError(f"{case} 缺少完整的同预算反演记录")
            losses = history["loss_before_update"]
            error = [model_metrics(vp, truth)["background_rmse_m_s"] for vp in history["vp_m_s"]]
            switch = int(history["ws_switch_after_update"]) if "ws_switch_after_update" in history else ITERATIONS
        metrics.update(best_background_rmse_m_s=min(error), best_background_update=int(updates[np.argmin(error)]))
        cases[case] = metrics
        line, = rmse_axis.plot(np.r_[0, updates], np.r_[initial["background_rmse_m_s"], error], label=label)
        loss_axis.plot(updates[:switch], losses[:switch] / losses[0], color=line.get_color())
        if switch < ITERATIONS:
            # 两种散度的绝对量级不同，各自用本段初始值显示下降历程。
            loss_axis.plot(updates[switch:], losses[switch:] / losses[switch], color=line.get_color(), linestyle="--")
    loss_axis.set(ylabel="Loss / first loss of stage", yscale="log")
    rmse_axis.set(xlabel="Completed updates", ylabel="Background RMSE (m/s)")
    for axis in (loss_axis, rmse_axis):
        axis.axvline(PHASE4_SWITCH, color="0.4", linestyle=":")
    rmse_axis.legend()
    fig.savefig(output / "inversion_history.png", dpi=150)
    plt.close(fig)

    pairs = [(label, references[0], case) for label, case in zip(labels[1:], references[1:] + tuple(PHASE4_CASES))
             if case in models and references[0] in models]
    if pairs:
        plot_phase3_velocity(output / "velocity_residual_comparison.png", pairs, models, truth)
    background_key = "background_rmse_m_s"
    if references[0] in cases:
        reference = cases[references[0]][background_key]
        for case in cases.values():
            case["background_gain_fraction_vs_l2"] = 1 - case[background_key] / reference
            case["passes_core_threshold"] = (case[background_key] <= 0.8 * reference and
                                             case[background_key] <= 0.8 * initial[background_key] and
                                             case["stripe_rms_m_s"] < 0.01 * case["stripe_reference_m_s"])
    save_json(output / "summary.json", dict(complete=len(cases) == len(labels), iterations=ITERATIONS,
                                            true_anomaly_contrast_m_s=model_metrics(truth, truth)["anomaly_contrast_m_s"],
                                            initial=initial, cases=cases))
    lines = ["# Phase 4 同预算对照", "", "速度指标以 m/s 计，首波时差以 ms 计。", "",
             "| 配置 | 背景 RMSE | 相对 L2 改善 | 异常对比度 | 条带 RMS | 首波时差 |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, case in zip(labels, references + tuple(PHASE4_CASES)):
        if case in cases:
            result = cases[case]
            lag = result["median_abs_lag_ms"]
            lag_text = "—" if lag is None else f"{lag:.1f}"
            gain = result.get("background_gain_fraction_vs_l2")
            gain_text = "—" if gain is None else f"{gain:.1%}"
            lines.append(f"| {label} | {result[background_key]:.1f} | {gain_text} | "
                         f"{result['anomaly_contrast_m_s']:.1f} | {result['stripe_rms_m_s']:.1f} | {lag_text} |")
    (output / "metrics_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Phase 4 汇总已写入 {output / 'summary.json'}。", flush=True)


def run_hard_refine_qc(root, device):
    """检查精修散度的方向导数及代表道 ±24 ms 局部时移。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    if config.get("baseline_profile") != "hard":
        raise RuntimeError("精修体检需要已锁定的硬基准")
    output = root / "stage2"
    output.mkdir(exist_ok=True)
    numerics = check_ws_balance_numerics(WS_SHARP_CONFIG)
    trace = check_trace_shift(directory, device, ws_config=WS_SHARP_CONFIG, output_directory=output,
                              local_span_s=0.024)
    # 剔除静音道会改变分块停止轮次。用实际炮集核对失配和压力梯度的数值误差。
    from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT

    obs = torch.as_tensor(data["p_obs"], device=device)
    with np.load(directory / "dip_ws_duot" / "final.npz") as archive:
        syn = torch.as_tensor(archive["p_syn"], device=device)
    mask = torch.as_tensor(data["trace_mask"], device=device)
    with torch.backends.cudnn.flags(deterministic=True):
        full_solver = Misfit_WS_dUOT(DT, **WS_SHARP_CONFIG)
        packed_solver = Misfit_WS_dUOT(DT, **WS_SHARP_CONFIG, trace_mask=mask)
        full_value, full_grad = ws_value_and_grad(full_solver, syn, obs)
        packed_value, packed_grad = ws_value_and_grad(packed_solver, syn, obs)
    torch.testing.assert_close(packed_value, full_value, rtol=1e-4, atol=1e-12)
    relative_gradient = float((packed_grad - full_grad).norm() / full_grad.norm().clamp_min(1e-12))
    muted_gradient_zero = not bool(packed_grad.transpose(1, 2)[~mask].count_nonzero())
    passed = (trace["passed"] and len(trace["local_minima_ms"]) == 1
              and muted_gradient_zero and relative_gradient <= 1e-3)
    save_json(output / "sharp_qc.json", dict(passed=passed, numerics=numerics, trace=trace,
                                             packed_relative_gradient_difference=relative_gradient,
                                             packed_muted_gradient_zero=muted_gradient_zero,
                                             data_sha256=sha256(directory / "data.npz"), ws_config=WS_SHARP_CONFIG))
    if not passed:
        raise RuntimeError("超细尺度未通过局部时移体检，详见 sharp_qc.json")
    print(f"硬基准超细尺度体检通过。{output / 'sharp_qc.json'}", flush=True)


def run_hard_refine(root, case, device):
    """从同一脱跳周终模精修，或从原始初模运行 100 轮余弦调度对照。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    if config.get("baseline_profile") != "hard":
        raise RuntimeError("精修入口需要已锁定的硬基准")
    stage2 = root / "stage2"
    output = stage2 / "grid_optimizer" if case in HARD_GRID_CASES else stage2
    case_output = output / case
    case_output.mkdir(parents=True, exist_ok=True)
    network = None
    expected_vp = None
    ws_config = None
    compact_traces = False
    cosine_min_lr = None
    grad_smooth = 0
    forw_illumination = False
    optimizer_name = "fresh Adam"
    extra_recipe = {}
    iterations = HARD_REFINE_ITERATIONS
    source = dict(reference="frozen_initial", data_sha256=sha256(directory / "data.npz"))
    if case == HARD_COSINE:
        iterations, learning_rate, cosine_min_lr = ITERATIONS, 1e-4, 1e-5
        ws_config = dict(WS_CONFIG, cache_observed=True)
    else:
        # 先校验阶段一的物理速度，再按参数化恢复网络或直接用该速度初始化网格。
        stage1 = directory / "dip_ws_duot"
        replay = stage2 / "stage1_replay" / "dip_ws_duot"
        if case in HARD_GRID_CASES or not (stage1 / "model_state.pt").is_file() or (
                case in (HARD_FINE_CNN, HARD_SMOOTH_GRID) and (replay / "model_state.pt").is_file()):
            stage1 = replay
        state_path = stage1 / "model_state.pt"
        metrics_path = stage1 / "metrics.json"
        if not state_path.is_file() or not metrics_path.is_file():
            raise RuntimeError("精修需要已完成的阶段一检查点，可先执行 --stage ablation")
        stage1_metrics = json.loads(metrics_path.read_text())
        if stage1_metrics["iterations"] != ITERATIONS or stage1_metrics["unresolved_fraction"] != 0.:
            raise RuntimeError("阶段一尚未完成全部可靠道的脱跳周")
        with np.load(stage1 / "final.npz") as archive:
            vp_start = archive["vp"]
        source.update(reference=str(stage1.relative_to(root)), model_state_sha256=sha256(state_path),
                      start_vp_sha256=hashlib.sha256(vp_start.tobytes()).hexdigest())
        if case == HARD_FINE_CNN:
            # 阶段一终模作为固定物理背景，细 CNN 只表示新速度增量。
            data["vp_init"] = vp_start
            iterations = ITERATIONS
            channels = (64, 32)
            calibration_path = case_output / "step_calibration.json"
            if calibration_path.is_file():
                calibration = json.loads(calibration_path.read_text())
                if calibration["source"] != source:
                    raise RuntimeError("首步标定与当前阶段一终模不匹配")
            else:
                rates = (1e-5, 1.5e-5, 1.75e-5, 2e-5, 2.5e-5, 5e-5, 7.5e-5, 1e-4)
                trial = make_fwi(directory, case, data, device, Misfit_waveform_L2(dt=DT),
                                 network=make_centered_cnn(device, channels=channels), nabc=config["nabc"])
                calibration, _ = first_step_diagnostic(trial, rates, data)
                calibration["source"] = source
                del trial
                save_json(calibration_path, calibration)
            selected = min(calibration["adam_first_steps"], key=lambda step: abs(step["interior_step_rms_m_s"] - 4.))
            learning_rate = selected["learning_rate"]
            extra_recipe.update(cnn_channels=channels, first_step=selected)
            print(f"{case} 首步标定 lr={learning_rate:g}，内部 RMS {selected['interior_step_rms_m_s']:.3f} m/s。",
                  flush=True)
            network = make_centered_cnn(device, channels=channels)
        elif case.startswith("dip_"):
            checkpoint = torch.load(state_path, map_location=device, weights_only=True)
            if checkpoint["reference_vp_sha256"] != hashlib.sha256(data["vp_init"].tobytes()).hexdigest():
                raise RuntimeError("精修检查点与冻结初模不匹配")
            network = make_centered_cnn(device)
            network.load_state_dict(checkpoint["model"])
            network.backbone.random_latent_vector = checkpoint["latent"]
            expected_vp = vp_start
            learning_rate = 1.5e-5
        else:
            data["vp_init"] = vp_start
            learning_rate = 5.
            if case == HARD_SMOOTH_GRID:
                iterations, learning_rate, grad_smooth = ITERATIONS, 8., 1
                # span=1 使用原生 smooth2d 的 3×3 归一化高斯核。
                extra_recipe["grad_smooth"] = grad_smooth
            elif case == HARD_NO_SMOOTH_GRID:
                iterations, learning_rate = ITERATIONS, 8.
                extra_recipe["grad_smooth"] = grad_smooth
            elif case == HARD_LBFGS_GRID:
                iterations, learning_rate = 60, 1.
                optimizer_name = "L-BFGS"
                extra_recipe.update(grad_smooth=grad_smooth, forw_illumination=forw_illumination,
                                    max_iter=1, history_size=15, line_search_fn="strong_wolfe",
                                    smooth_bound_margin_m_s=LBFGS_BOUND_MARGIN_M_S,
                                    quadratic_tikhonov_weight_x=LBFGS_TIKHONOV_WEIGHT,
                                    quadratic_tikhonov_weight_z=LBFGS_TIKHONOV_WEIGHT)
            elif case == HARD_ILLUM_GRID:
                iterations, learning_rate, cosine_min_lr = 150, 8., 1.5
                grad_smooth, forw_illumination = 1, True
                extra_recipe.update(grad_smooth=grad_smooth, forw_illumination=forw_illumination)
        if case.endswith("ws_sharp"):
            qc = json.loads((output / "sharp_qc.json").read_text())
            if (not qc["passed"] or qc["data_sha256"] != source["data_sha256"]
                    or qc["ws_config"] != json.loads(json.dumps(WS_SHARP_CONFIG))):
                raise RuntimeError("精修数据与超细尺度体检不匹配")
            ws_config = dict(WS_SHARP_CONFIG, cache_observed=True)
            compact_traces = True

    scheduler_name = "StepLR(50, 0.75)" if cosine_min_lr is None else "CosineAnnealingLR"
    if case == HARD_LBFGS_GRID:
        scheduler_name = "StepLR(1000, 1.0)"
    recipe = dict(source=source, iterations=iterations, initial_learning_rate=learning_rate,
                  optimizer=optimizer_name, scheduler=scheduler_name,
                  cosine_min_lr=cosine_min_lr, ws_duot=ws_config, compact_traces=compact_traces,
                  batch_size=len(SOURCE_X), **extra_recipe)
    recipe = json.loads(json.dumps(recipe))
    recipe_path = case_output / "recipe.json"
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise RuntimeError(f"已有实验配置与本次运行不一致：{recipe_path}")
    save_json(recipe_path, recipe)
    return run_case(directory, case, data, config, device, iterations=iterations, output_directory=output,
                    learning_rate=learning_rate, network=network, expected_vp=expected_vp, ws_config=ws_config,
                    save_network=case.startswith("dip_"), cosine_min_lr=cosine_min_lr, compact_traces=compact_traces,
                    grad_smooth=grad_smooth, forw_illumination=forw_illumination)


def run_hard_refine_report(root):
    """输出背景 RMSE、异常体速度对比、首波时差及采集脚印在精修前后的变化。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    if config.get("baseline_profile") != "hard":
        raise RuntimeError("精修汇总需要已锁定的硬基准")
    output = root / "stage2"
    output.mkdir(exist_ok=True)
    original = directory / "dip_ws_duot"
    replay = output / "stage1_replay" / "dip_ws_duot"
    folders = {"stage1_original": original, "stage1_replay": replay}
    folders.update({case: output / case for case in (HARD_COSINE,) + HARD_REFINE_CASES})
    vp_true = data["vp_true"]
    report = dict(true_anomaly_contrast_m_s=model_metrics(vp_true, vp_true)["anomaly_contrast_m_s"],
                  initial=model_metrics(data["vp_init"], vp_true),
                  background_depth_intervals_m=dict(interior=[4 * DZ, (NZ - 4) * DZ],
                                                    illuminated=[4 * DZ, 34 * DZ], deep=[34 * DZ, (NZ - 4) * DZ]),
                  cases={})
    models = {}
    labels = dict(zip(HARD_REFINE_CASES, ("CNN + sharp WS-dUOT (50)", "CNN + L2 (50)", "Grid + L2 (50)",
                                          "Fine CNN + L2 (100)", "Smooth Grid + L2 (100)")))
    labels.update(stage1_original="Original Stage 1", stage1_replay="Stage 1 replay")
    labels[HARD_COSINE] = "Cosine Stage 1"
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex="col", layout="constrained")
    background_key = "background_rmse_m_s"
    illuminated_key = "illuminated_background_rmse_m_s"
    for case, folder in folders.items():
        if not (folder / "metrics.json").is_file():
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        with np.load(folder / "history.npz") as history:
            updates = history["update"]
            if not np.array_equal(updates, np.arange(1, metrics["iterations"] + 1)):
                raise RuntimeError(f"{case} 缺少完整的迭代快照")
            vp_history = history["vp_m_s"]
        models[case] = vp_history[-1]
        trajectory = [model_metrics(vp, vp_true) for vp in vp_history]
        metrics.update(trajectory[-1])
        best = int(np.argmin([row[background_key] for row in trajectory]))
        metrics.update(best_background_rmse_m_s=trajectory[best][background_key], best_background_update=int(updates[best]),
                       background_rebound_m_s=metrics[background_key] - trajectory[best][background_key])
        report["cases"][case] = metrics
        is_refinement = case in HARD_REFINE_CASES
        update_offset = ITERATIONS if is_refinement else 0
        for axis, key in zip(axes[:, int(is_refinement)], (background_key, illuminated_key, "footprint_rms_m_s")):
            axis.plot(updates + update_offset, [row[key] for row in trajectory], label=labels[case])
    for column, title in enumerate(("Stage 1 schedules", "Stage 2 refinement")):
        axes[0, column].set(title=title, ylabel="Background RMSE (m/s)")
        axes[1, column].set(ylabel="50–425 m background RMSE (m/s)")
        axes[2, column].set(xlabel="Completed updates", ylabel="Footprint RMS (m/s)")
        if axes[0, column].get_lines():
            axes[0, column].legend(fontsize=7)
    fig.savefig(output / "inversion_history.png", dpi=150)
    plt.close(fig)
    if "stage1_replay" in models:
        report["replay_final_vp_rms_difference_m_s"] = rms(models["stage1_replay"] - models["stage1_original"])
    start_case = "stage1_replay" if "stage1_replay" in models else "stage1_original"
    display_cases = [case for case in (start_case,) + HARD_REFINE_CASES if case in models]
    if display_cases:
        plot_velocity_comparison(output / "velocity_comparison.png", vp_true,
                                 [vp_true] + [models[case] for case in display_cases],
                                 ["True Vp"] + [labels[case] for case in display_cases])
    report["complete"] = all(case in models for case in (HARD_COSINE,) + HARD_REFINE_CASES)
    save_json(output / "summary.json", report)
    lines = ["# 硬基准精修与退火对照", "", "速度指标以 m/s 计，首波时差以 ms 计。", "",
             "| 组别 | 背景 RMSE | 50–425 m 背景 RMSE | 425–750 m 背景 RMSE | 异常体对比度 | 采集脚印 RMS | 首波时差 | 未解析道 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, metrics in report["cases"].items():
        lag = metrics["median_abs_lag_ms"]
        lag_text = "—" if lag is None else f"{lag:.1f}"
        lines.append(f"| {case} | {metrics[background_key]:.1f} | {metrics[illuminated_key]:.1f} | "
                     f"{metrics['deep_background_rmse_m_s']:.1f} | {metrics['anomaly_contrast_m_s']:.1f} | "
                     f"{metrics['footprint_rms_m_s']:.1f} | {lag_text} | {metrics['unresolved_fraction']:.1%} |")
    (output / "metrics_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"硬基准精修汇总已写入 {output / 'summary.json'}。", flush=True)


def run_hard_grid_report(root):
    """从保存的 Vp 和压力记录汇总异常体及浅层尖峰，速度单位 m/s。"""
    directory = load_lock(root)
    data, config = load_candidate(directory)
    if config.get("baseline_profile") != "hard":
        raise RuntimeError("网格精修汇总需要已锁定的硬基准")
    stage2 = root / "stage2"
    output = stage2 / "grid_optimizer"
    output.mkdir(exist_ok=True)
    folders = {HARD_SMOOTH_GRID: stage2 / HARD_SMOOTH_GRID}
    folders.update({case: output / case for case in HARD_GRID_CASES})
    labels = dict(zip(folders, ("Smooth Adam (100)", "No-smooth Adam (100)",
                                "L-BFGS + Tikhonov (60)", "Illumination + cosine (150)")))
    vp_true = data["vp_true"]
    with np.load(stage2 / "stage1_replay" / "dip_ws_duot" / "final.npz") as reference:
        vp_start = reference["vp"]
    models = [vp_true, vp_start]
    titles = ["True Vp", "Stage 1 replay"]
    cases = {}
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 9), layout="constrained")
    for case, folder in folders.items():
        metrics_path = folder / "metrics.json"
        if not metrics_path.is_file():
            continue
        metrics = json.loads(metrics_path.read_text())
        with np.load(folder / "history.npz") as history:
            updates = history["update"]
            if not np.array_equal(updates, np.arange(1, metrics["iterations"] + 1)):
                raise RuntimeError(f"{case} 的逐轮快照不完整")
            vp_history = history["vp_m_s"]
            native_losses = history["loss_before_update"]
        vp_final = vp_history[-1]
        models.append(vp_final)
        titles.append(labels[case])
        trajectory = [model_metrics(vp, vp_true) for vp in vp_history]
        contrast = np.array([m["anomaly_contrast_m_s"] for m in trajectory])
        shallow = (vp_history[:, :4] - vp_true[:4]).max(axis=(1, 2))
        metrics.update(trajectory[-1])
        metrics.update(shallow_0_50_peak_positive_bias_m_s=float(shallow[-1]),
                       shallow_0_50_peak_absolute_error_m_s=float(np.abs(vp_final[:4] - vp_true[:4]).max()),
                       shallow_0_50_peak_increase_from_start_m_s=float((vp_final[:4] - vp_start[:4]).max()),
                       first_layer_peak_positive_bias_m_s=float((vp_final[:14] - vp_true[:14]).max()),
                       native_loss_increases=int(np.count_nonzero(np.diff(native_losses) > 0)),
                       best_anomaly_contrast_m_s=float(contrast.max()),
                       best_anomaly_update=int(updates[contrast.argmax()]),
                       reached_150_m_s=bool(contrast[-1] >= 150.))
        if case == HARD_LBFGS_GRID:
            with np.load(folder / "final.npz") as archive:
                pressure_residual = archive["p_syn"] - data["p_obs"]
            waveform_loss = np.sqrt(DT * np.square(pressure_residual, dtype=np.float64).sum(axis=1)).sum()
            vp_km_s = vp_final.astype(np.float64) / 1000.
            curvature = sum(np.square(np.diff(vp_km_s, n=2, axis=axis)).sum() for axis in (0, 1))
            metrics.update(final_waveform_loss=float(waveform_loss),
                           final_quadratic_tikhonov=float(LBFGS_TIKHONOV_WEIGHT * curvature))
        cases[case] = metrics
        axes[0].plot(updates, contrast, label=labels[case])
        axes[1].plot(updates, [m["illuminated_background_rmse_m_s"] for m in trajectory])
        axes[2].plot(updates, shallow)
    axes[0].axhline(150., color="0.45", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Anomaly contrast (m/s)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("50–425 m background RMSE (m/s)")
    axes[2].set(xlabel="Stage 2 updates", ylabel="Top 50 m peak bias (m/s)")
    fig.savefig(output / "inversion_history.png", dpi=150)
    plt.close(fig)
    plot_velocity_comparison(output / "velocity_comparison.png", vp_true, models, titles)
    report = dict(complete=all(case in cases for case in folders), cases=cases)
    if HARD_NO_SMOOTH_GRID in cases and HARD_SMOOTH_GRID in cases:
        report["smoothing_effect"] = {key: cases[HARD_SMOOTH_GRID][key] - cases[HARD_NO_SMOOTH_GRID][key]
                                      for key in ("anomaly_contrast_m_s", "illuminated_background_rmse_m_s",
                                                  "shallow_0_50_peak_positive_bias_m_s",
                                                  "shallow_0_50_peak_increase_from_start_m_s", "stripe_rms_m_s")}
    save_json(output / "summary.json", report)
    lines = ["# 硬基准网格优化对照", "", "速度指标以 m/s 计。", "",
             "| 组别 | 轮数 | 50–425 m 背景 RMSE | 异常体对比度 | 上部 50 m 最大正偏差 | 上部 50 m 最大增量 | 条带 RMS | 压力归一化残差 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, m in cases.items():
        lines.append(f"| {labels[case]} | {m['iterations']} | {m['illuminated_background_rmse_m_s']:.1f} | "
                     f"{m['anomaly_contrast_m_s']:.1f} | {m['shallow_0_50_peak_positive_bias_m_s']:.1f} | "
                     f"{m['shallow_0_50_peak_increase_from_start_m_s']:.1f} | "
                     f"{m['stripe_rms_m_s']:.1f} | {m['pressure_normalized_rmse']:.2%} |")
    (output / "metrics_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"网格优化汇总已写入 {output / 'summary.json'}。", flush=True)


def main():
    """解析阶段和输出目录，按同一套约定执行实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "baseline", "trace-qc", "ablation", "report",
                                             "diagnose", "followup", "followup-report", "depth-qc",
                                             "phase3-qc", "phase3", "phase3-report",
                                             "phase4-qc", "phase4", "phase4-report",
                                             "hard-refine-qc", "hard-refine", "hard-refine-report", "hard-grid-report"), required=True)
    parser.add_argument("--case", choices=FOLLOWUP_CASES + PHASE3_CASES + HARD_REFINE_CASES + HARD_GRID_CASES + (CNN_REPLAY, HARD_COSINE),
                        help="单组补测名称")
    parser.add_argument("--device", default="cuda:0", help="PyTorch 设备，例如 cuda:1 或 cpu")
    historical_root = Path(__file__).resolve().parent / "data" / "sc_wsuot_small"
    parser.add_argument("--out", type=Path, default=historical_root,
                        help="保留各候选数据、分组历史、QC 与汇总的输出目录")
    parser.add_argument("--hard", action="store_true", help="在独立 --out 目录筛选 ZeroInit-CNN 跳周基准")
    args = parser.parse_args()
    if args.stage == "followup" and args.case not in FOLLOWUP_CASES:
        parser.error("followup 阶段须指定对应的 --case")
    if args.stage == "phase3" and args.case not in PHASE3_CASES + (CNN_REPLAY,):
        parser.error("phase3 阶段须指定对应的 --case")
    if args.stage == "hard-refine" and args.case not in HARD_REFINE_CASES + HARD_GRID_CASES + (HARD_COSINE,):
        parser.error("hard-refine 阶段须指定对应的 --case")
    device = str(torch.device(args.device))
    root = args.out.resolve()
    if args.hard and (root == historical_root or historical_root in root.parents):
        parser.error("--hard 需要指定历史实验目录以外的 --out")
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare_candidate(root, 0, device, hard=args.hard)
    elif args.stage == "baseline":
        run_baseline(root, device, hard=args.hard)
    elif args.stage == "trace-qc":
        run_trace_qc(root, device)
    elif args.stage == "ablation":
        run_ablation(root, device)
    elif args.stage == "diagnose":
        run_diagnostics(root, device)
    elif args.stage == "followup":
        run_followup(root, args.case, device)
    elif args.stage == "followup-report":
        run_followup_report(root)
    elif args.stage == "depth-qc":
        run_depth_qc(root, device)
    elif args.stage == "phase3-qc":
        run_phase3_qc(root, device)
    elif args.stage == "phase3":
        run_phase3(root, args.case, device)
    elif args.stage == "phase3-report":
        run_phase3_report(root)
    elif args.stage == "phase4-qc":
        run_phase4_qc(root, device)
    elif args.stage == "phase4":
        run_phase4(root, device)
    elif args.stage == "phase4-report":
        run_phase4_report(root)
    elif args.stage == "hard-refine-qc":
        run_hard_refine_qc(root, device)
    elif args.stage == "hard-refine":
        run_hard_refine(root, args.case, device)
    elif args.stage == "hard-refine-report":
        run_hard_refine_report(root)
    elif args.stage == "hard-grid-report":
        run_hard_grid_report(root)
    else:
        run_report(root)


if __name__ == "__main__":
    main()
