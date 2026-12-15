"""S2-MultiScale v2：四阶段渐进分频 + 全程自适应 WS-dUOT vs L2 严格对照验证。

核心设计：
1. 物理模型（3000 m x 600 m, nx=240, nz=48, dx=dz=12.5 m, nt=1601, dt=1.5 ms）：
   - 上层 (0-250 m): 1900 m/s；下层 (250-600 m): 2500 -> 2800 m/s 缓正梯度；界面 z=250 m 半网格平均；
   - 界面下方椭圆高速异常体 (+250 m/s) 位于 (x=1550 m, z=350 m)。
   - 宽频低频友好震源子波 (f0=10 Hz)，确保 2-6 / 2-10 / 2-16 / 2-24 Hz 四频段均有充足信噪比。
2. 物理合理的初始模型 (--init-mode tomo, 默认)：
   - 对无异常体的背景速度做大尺度高斯平滑 (sigma=12) 后整体偏低 250 m/s：
     无任何界面/异常体细节，且在中低频制造真实周期跳跃，同时避免深部无照明区出现 -700 m/s 断崖。
3. 四阶段渐进分频（低频建背景 -> 高频抠细节）：
   - Stage 1 (2-6 Hz,  40 轮): 30 炮稀疏, offset>=600 m, CNN 重参数化, 大包络 WS-dUOT (J=7, bin=16)
   - Stage 2 (2-10 Hz, 40 轮): 30 炮稀疏, offset>=300 m, CNN 重参数化, 中包络 WS-dUOT (J=6, bin=12)
   - Stage 3 (2-16 Hz, 40 轮): 60 炮加密, 全偏移距, 像素网格 + TV + 纯波场有界照明 (max_gain=3.0, grad_smooth=2), 细包络 WS-dUOT (J=5, bin=8)
   - Stage 4 (2-24 Hz, 50 轮): 60 炮加密, 全偏移距, 像素网格 + TV + 纯波场有界照明 (max_gain=3.0, grad_smooth=0), 高分辨 WS-dUOT (J=4, bin=6)
   - 移除纯几何底部深度放大，从根源消除深部“W 状弯曲”伪影。
4. 严格三组公平对照（同分频、同初模、同加密、同照明）：
   - ms_l2             : 全程 Stage 1-4 使用 L2
   - ms_ws_duot        : 全程 Stage 1-4 使用频段自适应 WS-dUOT（核心验证组）
   - ms_ws_duot_hybrid : Stage 1-2 复用 ms_ws_duot，Stage 3-4 接 L2 高频相位精修（消融补充组）
5. A10 满性能配置：
   - BATCH=60（30 炮与 60 炮均单批全炮并行推进），checkpoint_segments=4，双卡并发调度。
"""

import argparse
import concurrent.futures
import datetime
import fcntl
import gc
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, correlate, sosfilt
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO))

import run_sc_wsuot_imaging as imaging
import run_sc_wsuot_wide as wide
from ADFWI.propagator.gradient_process import GradProcessor, smooth2d

small = imaging.small

# ---------- 物理网格与观测参数 ----------
NX, NZ = 240, 48
DX, DZ = 12.5, 12.5
DT = 0.0015
TOTAL_TIME_S = 2.4
NT = round(TOTAL_TIME_S / DT) + 1  # 1601
NABC = 32
ACQ_Z = 2
SOURCE_F0 = 10.0
SOURCE_DELAY = 0.25
VP_BOUND = (1350.0, 3200.0)
INTERFACE_Z_M = 250.0
INTERFACE_ROW = round(INTERFACE_Z_M / DZ)  # 20

# ---------- 硬件极限并行配置（适配 A10 23 GB） ----------
BATCH = 60
CHECKPOINT_SEGMENTS = 4
ADAM_EPS = 1e-12
TV_RATIO = 0.0125

# ---------- 四阶段渐进分频与自适应 WS-dUOT 调度 ----------
STAGES = (
    dict(
        name="stage1", high_hz=6, low_hz=2.0, updates=40, dense=False,
        offset_min_m=600.0, use_cnn=True, target_step=10.0,
        use_illumination=False, grad_smooth=0,
        ws=dict(frequencies=(3.0, 4.5, 6.0), J=7, epsilon=0.0081, rho=0.16,
                time_bin=16, chunk_size=512, max_iter=512, tolerance=1e-5, amplitude_floor=1e-6),
    ),
    dict(
        name="stage2", high_hz=10, low_hz=2.0, updates=40, dense=False,
        offset_min_m=300.0, use_cnn=True, target_step=8.0,
        use_illumination=False, grad_smooth=0,
        ws=dict(frequencies=(5.0, 7.5, 10.0), J=6, epsilon=0.0036, rho=0.09,
                time_bin=12, chunk_size=512, max_iter=512, tolerance=1e-5, amplitude_floor=1e-6),
    ),
    dict(
        name="stage3", high_hz=16, low_hz=2.0, updates=40, dense=True,
        offset_min_m=0.0, use_cnn=False, lr_start=8.0, lr_end=4.0,
        use_illumination=True, grad_smooth=2,
        ws=dict(frequencies=(8.0, 12.0, 16.0), J=5, epsilon=0.0020, rho=0.06,
                time_bin=8, chunk_size=256, max_iter=512, tolerance=1e-5, amplitude_floor=1e-6),
    ),
    dict(
        name="stage4", high_hz=24, low_hz=2.0, updates=50, dense=True,
        offset_min_m=0.0, use_cnn=False, lr_start=6.0, lr_end=1.5,
        use_illumination=True, grad_smooth=0,
        ws=dict(frequencies=(12.0, 18.0, 24.0), J=4, epsilon=0.0014, rho=0.045,
                time_bin=6, chunk_size=256, max_iter=512, tolerance=1e-5, amplitude_floor=1e-6),
    ),
)
BANDS = tuple(s["high_hz"] for s in STAGES)

ALL_CASES = ("ms_l2", "ms_ws_duot", "ms_ws_duot_hybrid")
CASE_LABELS = {
    "ms_l2": "Multi-Scale L2 (All 4 Stages)",
    "ms_ws_duot": "Multi-Scale WS-dUOT (All 4 Stages)",
    "ms_ws_duot_hybrid": "WS-dUOT (S1-S2) + L2 Phase (S3-S4)",
}
DEFAULT_ROOT_BASE = SCRIPT_DIR / "data" / "s2_multiscale_v2"


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(init_mode: str = "tomo"):
    """构建 3000 m x 600 m 速度模型与 60 炮全集 / 30 炮稀疏子集。"""
    x = DX * np.arange(NX)
    z = DZ * np.arange(NZ)
    zz, xx = np.meshgrid(z, x, indexing="ij")

    sx_dense = np.arange(25.0, 2976.0, 50.0)     # 60 shots (50 m)
    sparse_idx = np.arange(0, len(sx_dense), 2)  # 30 shots (100 m)
    rx = np.arange(0.0, 2976.0, 25.0)            # 120 receivers (25 m)

    source_x = np.rint(sx_dense / DX).astype(int)
    receiver_x = np.rint(rx / DX).astype(int)
    np.testing.assert_array_equal(x[source_x], sx_dense)
    np.testing.assert_array_equal(x[receiver_x], rx)

    # 背景真值速度（用于构造无异常体泄漏的 tomo 初模）
    lower = 2500.0 + 300.0 * np.clip((zz - INTERFACE_Z_M) / (z[-1] - INTERFACE_Z_M), 0.0, 1.0)
    bg = np.where(zz < INTERFACE_Z_M, 1900.0, lower)
    # 界面速度网格速度进行等效平均
    bg[zz == INTERFACE_Z_M] = (0.5 / 1900.0**2 + 0.5 / 2500.0**2) ** -0.5

    truth = bg.copy()
    anomaly = ((zz - 350.0) / 62.5) ** 2 + ((xx - 1550.0) / 150.0) ** 2 <= 1.0
    truth[anomaly] += 250.0

    if init_mode == "tomo":
        # 模拟走时层析初模：大尺度平滑无异常体背景 + 可控系统负偏置 (-250 m/s)
        # 看不出任何界面/异常体细节，制造真实周期跳跃，且无深部盲区 -700 m/s 断崖
        initial = np.clip(gaussian_filter(bg, sigma=12.0) - 250.0, VP_BOUND[0] + 50.0, VP_BOUND[1] - 50.0)
    elif init_mode == "hard":
        initial = 1600.0 + 500.0 * np.clip(zz / z[-1], 0.0, 1.0)
    elif init_mode == "layer1":
        initial = np.full_like(bg, 1900.0)
    elif init_mode == "linear":
        initial = 1900.0 + (800.0 / 600.0) * zz
    else:
        initial = gaussian_filter(bg, sigma=6.0)

    rho = np.full((NZ, NX), 2000.0, dtype=np.float32)
    offsets_dense = np.abs(sx_dense[:, None] - rx[None, :])

    cfg = dict(
        nx=NX, nz=NZ, dx_m=DX, dz_m=DZ, dt_s=DT, nt=NT,
        nabc=NABC, abc_type="split_pml",
        source_f0_hz=SOURCE_F0, source_delay_s=SOURCE_DELAY,
        acquisition_z=ACQ_Z, vp_bound_m_s=list(VP_BOUND),
        z_start_m=0.0, x_start_m=0.0,
        interface_z_m=INTERFACE_Z_M, interface_row=INTERFACE_ROW,
        center_x_m=[500.0, 2500.0],
        init_mode=init_mode,
        shots_sparse=int(len(sparse_idx)),
        shots_dense=int(len(sx_dense)),
        receivers=int(len(rx)),
        bands=list(BANDS),
        batch=BATCH,
        checkpoint_segments=CHECKPOINT_SEGMENTS,
    )
    data = dict(
        x_m=x.astype(np.float32),
        z_m=z.astype(np.float32),
        source_x=source_x,
        receiver_x=receiver_x,
        source_m=sx_dense.astype(np.float32),
        receiver_m=rx.astype(np.float32),
        sparse_shot_idx=sparse_idx,
        t=(np.arange(NT) * DT).astype(np.float32),
        offset_m=offsets_dense.astype(np.float32),
        vp_true=truth.astype(np.float32),
        vp_init=initial.astype(np.float32),
        rho=rho,
        anomaly=anomaly,
    )
    return data, cfg


def subset_data(data: dict, shot_idx: np.ndarray) -> dict:
    sub = dict(data)
    sub["source_x"] = data["source_x"][shot_idx]
    sub["source_m"] = data["source_m"][shot_idx]
    sub["offset_m"] = data["offset_m"][shot_idx]
    for high in BANDS:
        key = f"p_{high}"
        if key in data:
            sub[key] = data[key][shot_idx]
    return sub


def forward_pressure_batched(vp: np.ndarray, data: dict, cfg: dict, wavelet: np.ndarray,
                             device: str, batch: int = BATCH) -> np.ndarray:
    survey = imaging.make_survey(data, cfg, wavelet)
    model = imaging.make_model(vp, data["rho"], cfg, device, trainable=False)
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    prop.record_velocity = False
    n_shots = len(data["source_x"])
    chunks = []
    with torch.no_grad():
        for start in range(0, n_shots, batch):
            ids = np.arange(start, min(n_shots, start + batch))
            out = prop.forward(shot_index=ids, checkpoint_segments=0)["p"]
            chunks.append(out.cpu().numpy())
    pressure = np.concatenate(chunks, axis=0)
    if not np.isfinite(pressure).all():
        raise RuntimeError("正演压力包含非有限值")
    return pressure.astype(np.float32)


def smooth_tv_value(vp: torch.Tensor, alpha_x: float = 1.0, alpha_z: float = 0.25, delta: float = 15.0) -> torch.Tensor:
    gx = vp[:, 1:] - vp[:, :-1]
    gz = vp[1:, :] - vp[:-1, :]
    mag = torch.sqrt(alpha_x * gx[:-1, :].square() + alpha_z * gz[:, :-1].square() + delta**2) - delta
    return mag.sum() / 1000.0


def first_arrival_qc(p_obs: np.ndarray, p_syn: np.ndarray, offset_m: np.ndarray,
                     dt: float, peak_hz: float, min_offset: float = 1250.0) -> dict:
    half_cycle_ms = 500.0 / peak_hz
    mask = offset_m >= min_offset
    lags_ms = []
    max_shift = int(round(0.35 / dt))
    n_win = min(p_obs.shape[1], int(round(1.6 / dt)))
    mid = n_win - 1
    for s, r in np.argwhere(mask):
        a = p_obs[s, :n_win, r]
        b = p_syn[s, :n_win, r]
        if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
            continue
        xc = correlate(b, a, mode="full")
        lo, hi = max(0, mid - max_shift), min(len(xc), mid + max_shift + 1)
        lag = (lo + int(np.argmax(xc[lo:hi])) - mid) * dt
        lags_ms.append(abs(lag) * 1000.0)
    arr = np.asarray(lags_ms, dtype=np.float64)
    if arr.size == 0:
        return dict(count=0, median_abs_lag_ms=0.0, unresolved_pct=0.0, half_cycle_ms=half_cycle_ms)
    return dict(
        count=int(arr.size),
        median_abs_lag_ms=float(np.median(arr)),
        p90_abs_lag_ms=float(np.percentile(arr, 90)),
        unresolved_pct=float(100.0 * np.mean(arr >= half_cycle_ms)),
        half_cycle_ms=float(half_cycle_ms),
    )


def evaluate_model(vp: np.ndarray, data: dict, cfg: dict) -> dict:
    truth = data["vp_true"]
    anomaly = data["anomaly"]
    x = data["x_m"]
    z = data["z_m"]
    c_lo, c_hi = cfg["center_x_m"]
    core_cols = (x >= c_lo) & (x <= c_hi)

    err = vp - truth
    upper_rows = z < INTERFACE_Z_M
    mid_rows = (z >= INTERFACE_Z_M) & (z <= 425.0)
    deep_rows = z > 425.0

    profile = np.median(vp[:, core_cols], axis=1)
    true_profile = np.median(truth[:, core_cols], axis=1)
    jump250 = float(profile[INTERFACE_ROW + 2] - profile[INTERFACE_ROW - 2])
    true_jump250 = float(true_profile[INTERFACE_ROW + 2] - true_profile[INTERFACE_ROW - 2])

    host_ring = (
        (((z[:, None] - 350.0) / 100.0) ** 2 + ((x[None, :] - 1550.0) / 220.0) ** 2 <= 1.0)
        & (~anomaly)
        & (z[:, None] >= INTERFACE_Z_M + 25.0)
    )
    anom_contrast = float(vp[anomaly].mean() - vp[host_ring].mean())
    true_contrast = float(truth[anomaly].mean() - truth[host_ring].mean())

    return dict(
        full_rmse=float(small.rms(err)),
        core_rmse=float(small.rms(err[:, core_cols])),
        illum_0_425_rmse=float(small.rms(err[z <= 425.0][:, core_cols])),
        upper_0_250_rmse=float(small.rms(err[upper_rows][:, core_cols])),
        mid_250_425_rmse=float(small.rms(err[mid_rows][:, core_cols])),
        deep_425_600_rmse=float(small.rms(err[deep_rows][:, core_cols])),
        deep_425_600_bias=float(err[deep_rows][:, core_cols].mean()),
        anomaly_rmse=float(small.rms(err[anomaly])),
        anomaly_contrast=anom_contrast,
        true_anomaly_contrast=true_contrast,
        jump250=jump250,
        true_jump250=true_jump250,
    )


def prepare(root: Path, init_mode: str, device: str):
    """生成 60 炮 4 频段 (2-6 / 2-10 / 2-16 / 2-24 Hz) 独立归一化因果观测数据。"""
    cfg_path = root / "config.json"
    npz_path = root / "data.npz"
    if cfg_path.exists() and npz_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("data_sha256") == sha256_file(npz_path) and cfg.get("init_mode") == init_mode:
            print(f"[prepare] 复用已校验数据集: {root}", flush=True)
            return
    root.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    data, cfg = build_model(init_mode=init_mode)

    t0 = time.monotonic()
    _, raw_wavelet = small.wavelet(NT, DT, SOURCE_F0, t0=SOURCE_DELAY)
    print(f"[prepare] 正演生成 60 炮宽频原始记录 (f0={SOURCE_F0} Hz, {NX}x{NZ}, nt={NT}) ...", flush=True)
    raw_pressure = forward_pressure_batched(data["vp_true"], data, cfg, raw_wavelet, device, batch=BATCH)

    band_qc = {}
    check_idx = np.array([0, 19, 39, 59])
    for st in STAGES:
        high, low = st["high_hz"], st["low_hz"]
        sos = butter(4, [float(low), float(high)], fs=1.0 / DT, btype="bandpass", output="sos")
        wav = sosfilt(sos, raw_wavelet).astype(np.float32)
        p_band = sosfilt(sos, raw_pressure, axis=1).astype(np.float32)
        # 各频段按自身全炮集 RMS 独立归一化，确保 2-6 Hz 与 2-24 Hz 均有标准 O(1) 幅值
        gain = float(1.0 / max(small.rms(p_band), 1e-30))
        wav = (wav * gain).astype(np.float32)
        p_band = (p_band * gain).astype(np.float32)

        replay = forward_pressure_batched(data["vp_true"], subset_data(data, check_idx), cfg, wav, device, batch=4)
        rel_err = float(small.rms(replay - p_band[check_idx]) / small.rms(p_band[check_idx]))
        if rel_err >= 1e-4:
            raise RuntimeError(f"{low}-{high} Hz 回放误差过大: {rel_err:.3e}")

        spec = np.abs(np.fft.rfft(wav, 4096)) ** 2
        freq = np.fft.rfftfreq(4096, DT)
        f99 = float(freq[np.searchsorted(np.cumsum(spec), 0.99 * spec.sum())])
        peak_hz = float(freq[int(np.argmax(spec))])
        band_qc[str(high)] = dict(
            low_hz=low, gain=gain, replay_relative_error=rel_err,
            f99_hz=f99, source_peak_hz=peak_hz, min_ppw=float(1900.0 / (f99 * DX)),
        )
        data[f"p_{high}"] = p_band
        data[f"wavelet_{high}"] = wav
        print(f"[prepare] {low:.0f}-{high} Hz: replay_err={rel_err:.2e}, peak={peak_hz:.1f} Hz, f99={f99:.1f} Hz, ppw={band_qc[str(high)]['min_ppw']:.2f}", flush=True)

    # PML 尾波检查
    uniform_vp = np.full_like(data["vp_true"], VP_BOUND[1])
    p_uni = forward_pressure_batched(uniform_vp, subset_data(data, check_idx), cfg, data[f"wavelet_{BANDS[-1]}"], device, batch=4)
    tail_ratio = float(small.rms(p_uni[:, -100:]) / max(small.rms(p_uni[:, :NT // 2]), 1e-30))

    # 初始模型在 10 Hz 频段上的周期跳跃体检（30 炮稀疏集）
    sparse_sub = subset_data(data, data["sparse_shot_idx"])
    p_init_10 = forward_pressure_batched(data["vp_init"], sparse_sub, cfg, data["wavelet_10"], device, batch=BATCH)
    init_qc = first_arrival_qc(sparse_sub["p_10"], p_init_10, sparse_sub["offset_m"], DT, band_qc["10"]["source_peak_hz"])
    init_metrics = evaluate_model(data["vp_init"], data, cfg)

    save_npz(npz_path, **data)
    cfg.update(
        created_utc=now_utc(),
        bands_qc=band_qc,
        pml_qc=dict(tail_ratio=tail_ratio, cfl_axial=VP_BOUND[1] * DT / DX),
        initial_arrival_qc_10hz=init_qc,
        initial_model_metrics=init_metrics,
        data_sha256=sha256_file(npz_path),
        prepare_seconds=time.monotonic() - t0,
    )
    save_json(cfg_path, cfg)
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[prepare] 完成 ({cfg['prepare_seconds']:.1f}s) | PML tail={tail_ratio:.2e} | "
        f"Init Core={init_metrics['core_rmse']:.1f} m/s | "
        f"10Hz长偏移中位时差={init_qc['median_abs_lag_ms']:.1f} ms (未解决率 {init_qc['unresolved_pct']:.1f}%)",
        flush=True,
    )


def load_dataset(root: Path):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    with np.load(root / "data.npz") as arc:
        data = {k: arc[k] for k in arc.files}
    return data, cfg


class StageTrainer:
    """统一四阶段训练器：支持 CNN / 像素网格、自适应 WS-dUOT / L2、纯波场有界照明补偿及 TV。"""

    def __init__(self, vp_start: np.ndarray, data_stage: dict, cfg: dict, stage_cfg: dict,
                 loss_type: str, device: str, batch: int = BATCH):
        self.cfg = cfg
        self.stage_cfg = stage_cfg
        self.loss_type = loss_type  # "ws_duot" or "l2"
        self.device = device
        self.use_cnn = stage_cfg["use_cnn"]
        self.high_hz = stage_cfg["high_hz"]

        torch.manual_seed(small.SEED)
        np.random.seed(small.SEED)

        self.network = wide.make_network(vp_start.shape, device) if self.use_cnn else None
        self.model = imaging.make_model(vp_start.copy(), data_stage["rho"], cfg, device, network=self.network, trainable=True)
        self.survey = imaging.make_survey(data_stage, cfg, data_stage[f"wavelet_{self.high_hz}"])
        self.prop = imaging.make_propagator(self.model, self.survey, device, config=cfg)
        self.prop.record_velocity = False

        self.obs = torch.as_tensor(data_stage[f"p_{self.high_hz}"], device=device)
        off_min = stage_cfg["offset_min_m"]
        mask_all = (data_stage["offset_m"] >= off_min) if off_min > 0.0 else None

        self.batches = []
        n_shots = len(data_stage["source_x"])
        for start in range(0, n_shots, batch):
            ids = np.arange(start, min(n_shots, start + batch))
            m = mask_all[ids] if mask_all is not None else None
            m_t = torch.as_tensor(m[:, None, :], device=device) if m is not None else None
            if loss_type == "ws_duot":
                loss = imaging.Misfit_WS_dUOT(
                    cfg["dt_s"], **stage_cfg["ws"], cache_observed=True,
                    trace_normalize=False, normalize_mass=False,
                    pre_trace_normalize=True, trace_mask=m,
                )
            else:
                loss = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
            self.batches.append((ids, m_t, self.obs[ids], loss))

        # 仅在像素网格高频阶段使用轻度梯度平滑；纯波场有界照明补偿改在 Adam 更新步长侧施加，
        # 避免静态空间正权重在梯度侧被 Adam 的逐元素自适应步长抵消。
        self.use_illumination = (not self.use_cnn) and bool(stage_cfg["use_illumination"])
        if not self.use_cnn and stage_cfg["grad_smooth"] > 0:
            self.grad_proc = GradProcessor(
                grad_mute=0,
                grad_smooth=stage_cfg["grad_smooth"],
                norm_grad=False,
                forw_illumination=False,
            )
        else:
            self.grad_proc = None

    def data_gradient(self):
        self.model.zero_grad(set_to_none=True)
        g_vp = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(self.model.vp)
        objective, max_res, max_it = 0.0, 0.0, 0
        n_total = len(self.obs)
        for ids, m_t, target, loss in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=CHECKPOINT_SEGMENTS)
            self.model.vp.retain_grad()
            syn = fields["p"]
            if self.loss_type == "ws_duot":
                val = loss.forward(syn, target) / n_total
            else:
                if m_t is not None:
                    val = loss.forward(syn * m_t, target * m_t) / n_total
                else:
                    val = loss.forward(syn, target) / n_total
            if not torch.isfinite(val):
                raise RuntimeError(f"[{self.stage_cfg['name']}][{self.loss_type}] 失配非有限")
            val.backward()
            g_vp += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(val.detach())
            if hasattr(loss, "last_residual") and loss.last_residual is not None:
                max_res = max(max_res, float(loss.last_residual))
                max_it = max(max_it, int(loss.last_iterations or 0))
        if not torch.isfinite(g_vp).all():
            raise RuntimeError(f"[{self.stage_cfg['name']}][{self.loss_type}] Vp 梯度非有限")
        return objective, g_vp, energy, dict(max_residual_s2=max_res, max_iterations=max_it)

    def _process_pixel_grad(self, g_vp: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        if self.grad_proc is None:
            return g_vp
        g_np = g_vp.cpu().numpy()
        g_comp = self.grad_proc.forward(self.cfg["nx"], self.cfg["nz"], VP_BOUND[1], g_np.copy(), forw=None)
        n_orig = float(np.linalg.norm(g_np))
        n_comp = float(np.linalg.norm(g_comp))
        if n_comp > 0:
            g_comp *= (n_orig / n_comp)
        return torch.as_tensor(g_comp, device=self.device, dtype=g_vp.dtype)

    def _illumination_step_gain(self, energy: torch.Tensor) -> torch.Tensor:
        """基于前向波场能量计算有界、RMS 归一化的更新步长倍率，使照明补偿在 Adam 下真实生效。"""
        e_np = energy.detach().cpu().numpy()
        illum = smooth2d(e_np, span=12)
        max_val = float(np.max(illum))
        if max_val <= 0.0:
            return torch.ones_like(energy)
        normalized = illum / (max_val + 1e-5)
        stabilized = np.maximum(normalized, 0.08)
        comp = np.minimum(3.0, np.power(stabilized, -0.5))
        rms_gain = float(np.sqrt(np.mean(np.square(comp, dtype=np.float64))))
        if rms_gain > 0.0:
            comp = comp / rms_gain
        return torch.as_tensor(comp, device=self.device, dtype=energy.dtype)

    def calibrate_tv(self) -> float:
        if self.use_cnn:
            return 0.0
        _, gd, energy, _ = self.data_gradient()
        gd = self._process_pixel_grad(gd, energy)
        nz, nx = gd.shape
        interior = np.zeros((nz, nx), dtype=bool)
        interior[3:nz - 2, 12:nx - 12] = True
        q = self.model.vp.detach().clone().requires_grad_()
        gt, = torch.autograd.grad(smooth_tv_value(q), q)
        d_sq = float(gd[interior].double().square().sum())
        t_sq = float(gt[interior].double().square().sum())
        if min(d_sq, t_sq) <= 0.0:
            return 0.0
        return TV_RATIO * math.sqrt(d_sq / t_sq)

    def step(self, optimizer, tv_coeff: float = 0.0):
        before = self.model.get_model("vp").copy()
        obj, gd, energy, sk = self.data_gradient()
        tval = 0.0
        if self.use_cnn:
            optimizer.step()
            self.model.forward()
        else:
            gd_eff = self._process_pixel_grad(gd, energy)
            if tv_coeff > 0.0:
                q = self.model.vp.detach().clone().requires_grad_()
                tv = tv_coeff * smooth_tv_value(q)
                gt, = torch.autograd.grad(tv, q)
                tval = float(tv.detach())
                gd_eff = gd_eff + gt.detach()
            vp_before = self.model.vp.detach().clone()
            self.model.vp.grad = gd_eff
            optimizer.step()
            with torch.no_grad():
                if self.use_illumination:
                    gain = self._illumination_step_gain(energy)
                    self.model.vp.copy_(vp_before + gain * (self.model.vp - vp_before))
                self.model.vp.clamp_(VP_BOUND[0], VP_BOUND[1])
            self.model.forward()
        after = self.model.get_model("vp").copy()
        return after, obj, tval, float(small.rms(after - before)), sk


def calibrate_cnn_lr(vp_start: np.ndarray, data_stage: dict, cfg: dict, stage_cfg: dict,
                     loss_type: str, device: str) -> float:
    """标定 CNN 首步 Adam 学习率，使核心区首步实际速度更新 RMS 对齐 target_step。"""
    trainer = StageTrainer(vp_start, data_stage, cfg, stage_cfg, loss_type=loss_type, device=device, batch=BATCH)
    trainer.data_gradient()
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    saved = [p.detach().clone() for p in params]
    saved_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    x = data_stage["x_m"]
    core_cols = (x >= cfg["center_x_m"][0]) & (x <= cfg["center_x_m"][1])
    vp0 = trainer.model.get_model("vp").copy()
    target = stage_cfg["target_step"]

    lr = 1e-4
    for _ in range(7):
        with torch.no_grad():
            for p, s, g in zip(params, saved, saved_grads):
                p.copy_(s)
                p.grad = None if g is None else g.clone()
        opt = torch.optim.Adam(params, lr=lr, eps=ADAM_EPS)
        opt.step()
        trainer.model.forward()
        vp1 = trainer.model.get_model("vp").copy()
        rms = float(small.rms((vp1 - vp0)[:, core_cols]))
        if abs(rms - target) <= 1.2:
            break
        lr = lr * (target / max(rms, 1e-6))
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return float(lr)


def stage_loss_type(case: str, stage_idx: int) -> str:
    if case == "ms_l2":
        return "l2"
    if case == "ms_ws_duot":
        return "ws_duot"
    # ms_ws_duot_hybrid: Stage 1-2 WS-dUOT, Stage 3-4 L2 phase refinement
    return "ws_duot" if stage_idx < 2 else "l2"


def run_case(root: Path, case: str, device: str, start_stage: int = 0):
    """运行单个对照组的四阶段反演，每阶段落盘快照以供对比分析与断点续跑。"""
    torch.cuda.set_device(device)
    data, cfg = load_dataset(root)
    data_sparse = subset_data(data, data["sparse_shot_idx"])
    out = root / case
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists() and (out / "final.npz").exists():
        print(f"[{case}] 已完成，跳过", flush=True)
        return

    # hybrid 组从 ms_ws_duot 的 Stage 2 终模接续（Stage 1-2 完全一致）
    vp = data["vp_init"].copy()
    history = []
    global_step = 0
    t_all = time.monotonic()

    if start_stage > 0 and case == "ms_ws_duot_hybrid":
        src = root / "ms_ws_duot"
        with np.load(src / "stage2.npz") as arc:
            vp = arc["vp"].copy()
        for prev in ("stage1", "stage2"):
            with np.load(src / f"{prev}.npz") as arc:
                save_npz(out / f"{prev}.npz", vp=arc["vp"])
        if (src / "history.json").exists():
            src_hist = json.loads((src / "history.json").read_text(encoding="utf-8"))["updates"]
            history = [h for h in src_hist if h["stage"] in ("stage1", "stage2")]
            global_step = len(history)
        print(f"[{case}] 从 ms_ws_duot Stage 2 终模接续 Stage 3-4 ({device})", flush=True)

    for s_idx in range(start_stage, len(STAGES)):
        st = STAGES[s_idx]
        s_name = st["name"]
        ltype = stage_loss_type(case, s_idx)
        stage_data = data if st["dense"] else data_sparse
        n_updates = st["updates"]

        if st["use_cnn"]:
            lr = calibrate_cnn_lr(vp, stage_data, cfg, st, loss_type=ltype, device=device)
        else:
            lr = st["lr_start"]

        trainer = opt = sched = None
        try:
            trainer = StageTrainer(vp, stage_data, cfg, st, loss_type=ltype, device=device, batch=BATCH)
            tv_coeff = trainer.calibrate_tv()
            opt = torch.optim.Adam(trainer.model.parameters(), lr=lr, eps=ADAM_EPS)
            if st["use_cnn"]:
                sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(n_updates // 2, 1), gamma=0.75)
            else:
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_updates - 1, 1), eta_min=st["lr_end"])

            print(
                f"[{case}][{s_name}][{st['high_hz']}Hz|{ltype}] 启动 {n_updates} 轮 "
                f"({len(stage_data['source_x'])} 炮, BATCH={BATCH}, cnn={st['use_cnn']}, "
                f"illum={st['use_illumination']}, lr={lr:.3e}, tv={tv_coeff:.3e}, {device})",
                flush=True,
            )
            for step in range(1, n_updates + 1):
                t0 = time.monotonic()
                vp, obj, tval, dv_rms, sk = trainer.step(opt, tv_coeff=tv_coeff)
                sched.step()
                torch.cuda.synchronize(device)
                dt_s = time.monotonic() - t0
                m = evaluate_model(vp, data, cfg)
                global_step += 1
                history.append(dict(
                    update=global_step, stage=s_name, band_hz=st["high_hz"], loss_type=ltype,
                    loss=obj, loss_tv=tval, delta_vp_rms=dv_rms, seconds=dt_s,
                    sinkhorn_iters=sk["max_iterations"], model=m,
                ))
                if step == 1 or step % 10 == 0 or step == n_updates:
                    print(
                        f"[{case}][{s_name}] {step:2d}/{n_updates} loss={obj:.4g} "
                        f"Core={m['core_rmse']:.1f} Illum(0-425)={m['illum_0_425_rmse']:.1f} "
                        f"Up={m['upper_0_250_rmse']:.1f} Mid={m['mid_250_425_rmse']:.1f} "
                        f"Deep={m['deep_425_600_rmse']:.1f} Anom={m['anomaly_rmse']:.1f} "
                        f"Cont={m['anomaly_contrast']:+.1f} J250={m['jump250']:+.1f} "
                        f"sk={sk['max_iterations']} dt={dt_s:.2f}s",
                        flush=True,
                    )

            save_npz(out / f"{s_name}.npz", vp=vp)
            save_json(out / "history.json", dict(updates=history))
        finally:
            del trainer, opt, sched
            gc.collect()
            torch.cuda.empty_cache()

    # 终模评估（在 10 Hz 稀疏集上检查长偏移距首波对齐）
    p_syn_10 = forward_pressure_batched(vp, data_sparse, cfg, data["wavelet_10"], device, batch=BATCH)
    arr_qc = first_arrival_qc(data_sparse["p_10"], p_syn_10, data_sparse["offset_m"], DT, cfg["bands_qc"]["10"]["source_peak_hz"])
    final_m = evaluate_model(vp, data, cfg)
    final_m.update(arrival_qc_10hz=arr_qc, wall_seconds=time.monotonic() - t_all, updates=global_step, device=device)

    save_npz(out / "final.npz", vp=vp)
    save_json(out / "metrics.json", final_m)
    print(f"[{case}] 全部 4 阶段完成 ({final_m['wall_seconds'] / 60.0:.1f} min) | Core={final_m['core_rmse']:.1f} | Anom={final_m['anomaly_rmse']:.1f}", flush=True)


def preflight(root: Path, device: str):
    """全面验证四个频段在 BATCH=60、checkpoint_segments=4 下的显存、单步耗时与 WS-dUOT Sinkhorn 收敛性。"""
    torch.cuda.set_device(device)
    data, cfg = load_dataset(root)
    data_sparse = subset_data(data, data["sparse_shot_idx"])
    total_mem = torch.cuda.get_device_properties(device).total_memory

    checks = {}
    est_ws_sec = 0.0
    est_l2_sec = 0.0
    for st in STAGES:
        s_name = st["name"]
        stage_data = data if st["dense"] else data_sparse
        for ltype in ("ws_duot", "l2"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            tr = StageTrainer(data["vp_init"], stage_data, cfg, st, loss_type=ltype, device=device, batch=BATCH)
            torch.cuda.synchronize(device)
            t0 = time.monotonic()
            obj, gd, en, sk = tr.data_gradient()
            torch.cuda.synchronize(device)
            dt_s = time.monotonic() - t0
            res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            del tr, gd, en
            gc.collect()
            torch.cuda.empty_cache()
            ok = bool(res_gb < 0.85 * (total_mem / (1024**3)))
            checks[f"{s_name}_{ltype}"] = dict(
                shots=len(stage_data["source_x"]),
                step_seconds=dt_s,
                peak_allocated_gb=alloc_gb,
                peak_reserved_gb=res_gb,
                sinkhorn=sk,
                passed=ok,
            )
            if ltype == "ws_duot":
                est_ws_sec += st["updates"] * dt_s
            else:
                est_l2_sec += st["updates"] * dt_s
            print(
                f"[preflight] {s_name:6s} {ltype:7s} ({len(stage_data['source_x']):2d}炮, BATCH={BATCH}): "
                f"dt={dt_s:.2f}s alloc={alloc_gb:.2f}GB res={res_gb:.2f}GB sk_it={sk['max_iterations']} ok={ok}",
                flush=True,
            )

    est_hybrid_s34 = (STAGES[2]["updates"] * checks["stage3_l2"]["step_seconds"]
                      + STAGES[3]["updates"] * checks["stage4_l2"]["step_seconds"])
    est_dual_gpu_min = max(est_ws_sec, est_l2_sec + est_hybrid_s34) / 60.0
    payload = dict(
        created_utc=now_utc(),
        device=device,
        batch=BATCH,
        checkpoint_segments=CHECKPOINT_SEGMENTS,
        estimated_dual_gpu_total_minutes=est_dual_gpu_min,
        passed=all(v["passed"] for v in checks.values()),
        checks=checks,
    )
    save_json(root / "preflight.json", payload)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[preflight] passed={payload['passed']} | 预估双卡总耗时 ~{est_dual_gpu_min:.1f} min", flush=True)
    if not payload["passed"]:
        raise RuntimeError("Preflight 未通过")


def make_report(root: Path):
    """生成三组终模定量对比表、终模速度/残差图、WS-dUOT 四阶段演化图、垂向剖面图与收敛曲线图。"""
    data, cfg = load_dataset(root)
    vp_true, vp_init = data["vp_true"], data["vp_init"]
    x_m, z_m = data["x_m"], data["z_m"]
    init_m = cfg["initial_model_metrics"]
    init_q = cfg["initial_arrival_qc_10hz"]

    rows = [
        f"| Initial ({cfg['init_mode']}) | {init_m['core_rmse']:.1f} | {init_m['illum_0_425_rmse']:.1f} | "
        f"{init_m['upper_0_250_rmse']:.1f} | {init_m['mid_250_425_rmse']:.1f} | "
        f"{init_m['deep_425_600_rmse']:.1f} ({init_m['deep_425_600_bias']:+.1f}) | "
        f"{init_m['anomaly_rmse']:.1f} ({init_m['anomaly_contrast']:+.1f}) | "
        f"{init_m['jump250']:+.1f} | {init_q['median_abs_lag_ms']:.1f} ms ({init_q['unresolved_pct']:.1f}%) | - |"
    ]
    summary = dict(updated_utc=now_utc(), initial=init_m, cases={})
    finals = [("True Vp", vp_true), ("Initial", vp_init)]

    for case in ALL_CASES:
        m_path = root / case / "metrics.json"
        v_path = root / case / "final.npz"
        if not (m_path.exists() and v_path.exists()):
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        summary["cases"][case] = m
        q = m["arrival_qc_10hz"]
        rows.append(
            f"| {case} | {m['core_rmse']:.1f} | {m['illum_0_425_rmse']:.1f} | "
            f"{m['upper_0_250_rmse']:.1f} | {m['mid_250_425_rmse']:.1f} | "
            f"{m['deep_425_600_rmse']:.1f} ({m['deep_425_600_bias']:+.1f}) | "
            f"{m['anomaly_rmse']:.1f} ({m['anomaly_contrast']:+.1f}) | "
            f"{m['jump250']:+.1f} | {q['median_abs_lag_ms']:.1f} ms ({q['unresolved_pct']:.1f}%) | "
            f"{m['wall_seconds'] / 60.0:.1f} min |"
        )
        with np.load(v_path) as arc:
            finals.append((CASE_LABELS[case], arc["vp"]))

    header = [
        f"Init mode: {cfg['init_mode']} | True Jump250: {init_m['true_jump250']:+.1f} m/s | True Anomaly Contrast: {init_m['true_anomaly_contrast']:+.1f} m/s\n",
        "| Case | Core RMSE | 0-425 m RMSE | 0-250 m | 250-425 m | 425-600 m (Bias) | Anomaly RMSE (Contrast) | Jump250 | 10Hz Lag (Unres) | Wall Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    (root / "comparison_table.md").write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    save_json(root / "comparison_summary.json", summary)

    extent = [float(x_m[0]), float(x_m[-1]), float(z_m[-1]), float(z_m[0])]

    # 1. 终模速度与残差对比图
    ncols = len(finals)
    fig, axes = plt.subplots(2, ncols, figsize=(3.9 * ncols, 5.4), sharex=True, sharey=True)
    res_lim = max(float(np.abs(vp - vp_true).max()) for _, vp in finals[1:]) if ncols > 1 else 500.0
    for idx, (label, vp) in enumerate(finals):
        im0 = axes[0, idx].imshow(vp, extent=extent, aspect="auto", cmap="viridis", vmin=1500.0, vmax=3050.0)
        axes[0, idx].set_title(label, fontsize=9)
        im1 = axes[1, idx].imshow(vp - vp_true, extent=extent, aspect="auto", cmap="RdBu_r", vmin=-res_lim, vmax=res_lim)
        axes[1, idx].set_xlabel("Distance (m)")
    axes[0, 0].set_ylabel("Depth (m)")
    axes[1, 0].set_ylabel("Depth (m)")
    fig.colorbar(im0, ax=axes[0, :].tolist(), fraction=0.015, pad=0.01, label="Vp (m/s)")
    fig.colorbar(im1, ax=axes[1, :].tolist(), fraction=0.015, pad=0.01, label="Vp - True (m/s)")
    fig.savefig(root / "comparison_velocity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. 全程多尺度 WS-dUOT 四阶段演化图 (Initial -> S1 6Hz -> S2 10Hz -> S3 16Hz -> S4 24Hz)
    ws_dir = root / "ms_ws_duot"
    stage_panels = [("Initial", vp_init)]
    for st in STAGES:
        p = ws_dir / f"{st['name']}.npz"
        if p.exists():
            with np.load(p) as arc:
                stage_panels.append((f"WS-dUOT {st['name'].upper()} ({st['high_hz']} Hz)", arc["vp"]))
    if len(stage_panels) > 1:
        stage_panels.append(("True Vp", vp_true))
        nc = len(stage_panels)
        fig, axes = plt.subplots(2, nc, figsize=(3.5 * nc, 5.2), sharex=True, sharey=True)
        rl = max(float(np.abs(vp - vp_true).max()) for _, vp in stage_panels[:-1])
        for i, (lbl, vp) in enumerate(stage_panels):
            im0 = axes[0, i].imshow(vp, extent=extent, aspect="auto", cmap="viridis", vmin=1500.0, vmax=3050.0)
            axes[0, i].set_title(lbl, fontsize=9)
            im1 = axes[1, i].imshow(vp - vp_true, extent=extent, aspect="auto", cmap="RdBu_r", vmin=-rl, vmax=rl)
            axes[1, i].set_xlabel("Distance (m)")
        axes[0, 0].set_ylabel("Depth (m)")
        axes[1, 0].set_ylabel("Depth (m)")
        fig.colorbar(im0, ax=axes[0, :].tolist(), fraction=0.014, pad=0.01, label="Vp (m/s)")
        fig.colorbar(im1, ax=axes[1, :].tolist(), fraction=0.014, pad=0.01, label="Vp - True (m/s)")
        fig.savefig(root / "ws_duot_stage_evolution.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # 3. 过异常体垂向剖面图 (x=1550 m)
    col_anom = int(np.argmin(np.abs(x_m - 1550.0)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(vp_true[:, col_anom], z_m, "k-", lw=2.2, label="True Vp")
    ax.plot(vp_init[:, col_anom], z_m, "k--", lw=1.4, label="Initial")
    for label, vp in finals[2:]:
        ax.plot(vp[:, col_anom], z_m, lw=1.8, label=label)
    ax.invert_yaxis()
    ax.set_xlabel("Vp (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Vertical Vp Profile at x = 1550 m (Through Anomaly)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(root / "center_profiles.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. 收敛曲线图
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.8))
    for case in ALL_CASES:
        h_path = root / case / "history.json"
        if not h_path.exists():
            continue
        hist = json.loads(h_path.read_text(encoding="utf-8"))["updates"]
        xs = [h["update"] for h in hist]
        axes[0].plot(xs, [h["model"]["core_rmse"] for h in hist], label=CASE_LABELS[case])
        axes[1].plot(xs, [h["model"]["anomaly_rmse"] for h in hist], label=CASE_LABELS[case])
        axes[2].plot(xs, [h["model"]["jump250"] for h in hist], label=CASE_LABELS[case])
    for ax, title in zip(axes, ("Core 0-600 m RMSE (m/s)", "Anomaly RMSE (m/s)", "250 m Interface Jump (m/s)")):
        ax.set_title(title)
        ax.set_xlabel("Update")
        for b in (40, 80, 120):
            ax.axvline(b, color="gray", ls=":", lw=0.8)
        ax.grid(True, alpha=0.3)
    axes[2].axhline(init_m["true_jump250"], color="k", ls="--", lw=1.0)
    axes[0].legend(fontsize=7.5)
    fig.savefig(root / "comparison_history.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] 报告与图表已更新: {root / 'comparison_table.md'}", flush=True)


def run_suite(root: Path, devices: list):
    """双卡满载调度：cuda:0 跑全程 ms_ws_duot，cuda:1 先跑 ms_l2 再接续 ms_ws_duot_hybrid (S3-S4)。"""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(root / "run_status.json", dict(state="running", pid=os.getpid(), utc=now_utc(), devices=devices, cases=list(ALL_CASES)))

        if len(devices) >= 2:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                f_ws = pool.submit(run_case, root, "ms_ws_duot", devices[0], 0)
                f_l2 = pool.submit(run_case, root, "ms_l2", devices[1], 0)
                # 等待 ms_l2 完成后，等待 ms_ws_duot/stage2.npz 就绪即刻在 gpu1 启动 hybrid Stage 3-4
                f_l2.result()
                make_report(root)
                while not (root / "ms_ws_duot" / "stage2.npz").exists():
                    if f_ws.done():
                        f_ws.result()
                        break
                    time.sleep(2.0)
                f_hyb = pool.submit(run_case, root, "ms_ws_duot_hybrid", devices[1], 2)
                f_ws.result()
                f_hyb.result()
        else:
            dev = devices[0]
            run_case(root, "ms_ws_duot", dev, 0)
            make_report(root)
            run_case(root, "ms_l2", dev, 0)
            make_report(root)
            run_case(root, "ms_ws_duot_hybrid", dev, 2)

        make_report(root)
        save_json(root / "run_status.json", dict(state="completed", pid=os.getpid(), utc=now_utc(), devices=devices, cases=list(ALL_CASES)))
        print(f"S2_MULTISCALE_V2_COMPLETED: {root / 'comparison_table.md'}", flush=True)


def _run_in_spawn(fn, *args, **kwargs):
    """在独立 spawn 子进程中执行单次 GPU 任务，退出后彻底销毁 CUDA 上下文，防止主进程残留显存。"""
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        return pool.submit(fn, *args, **kwargs).result()


def parse_devices(dev_arg: str) -> list:
    if dev_arg == "both":
        if torch.cuda.device_count() < 2:
            raise RuntimeError(f"--device both 需要至少 2 张 GPU，当前检测到 {torch.cuda.device_count()} 张")
        return ["cuda:0", "cuda:1"]
    return [d.strip() for d in dev_arg.split(",") if d.strip()]


def main():
    parser = argparse.ArgumentParser(description="S2-MultiScale v2 四阶段自适应 WS-dUOT 综合反演")
    parser.add_argument("action", choices=("prepare", "preflight", "run", "report", "all"))
    parser.add_argument("--init-mode", choices=("tomo", "hard", "easy", "layer1", "linear"), default="tomo")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--device", default="both")
    args = parser.parse_args()

    root = args.root or (DEFAULT_ROOT_BASE / args.init_mode)
    devices = parse_devices(args.device)

    if args.action == "all":
        _run_in_spawn(prepare, root, init_mode=args.init_mode, device=devices[0])
        _run_in_spawn(preflight, root, device=devices[0])
        run_suite(root, devices=devices)
    else:
        if args.action == "prepare":
            prepare(root, init_mode=args.init_mode, device=devices[0])
        elif args.action == "preflight":
            preflight(root, device=devices[0])
        elif args.action == "run":
            run_suite(root, devices=devices)
        elif args.action == "report":
            make_report(root)


if __name__ == "__main__":
    main()
