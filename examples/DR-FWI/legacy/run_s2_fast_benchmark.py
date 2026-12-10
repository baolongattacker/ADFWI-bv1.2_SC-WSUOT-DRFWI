"""S2-Fast 大偏移距 + 炮集加密 + 照明补偿综合基准测试脚本。

模型与策略设计：
1. 物理尺寸：3000 m x 600 m (nx=240, nz=48, dx=dz=12.5 m)，宽高比 5:1，均被 16 整除；
   - 上层 (0-250 m): 1900 m/s
   - 下层 (250-600 m): 2500 -> 2800 m/s 缓正梯度（回转波可照明深部）
   - 界面 (z=250 m): 半网格压缩率平均
   - 异常体: 位于界面下方 (x=1550 m, z=350 m) 的椭圆高速体 (+250 m/s, rx=150 m, rz=62.5 m)
   - 折射首波交越距 ~1220 m，最大偏移距 ~2950 m，大偏移距策略物理有效。
2. 双初始模型模式：
   - --mode hard (默认): 线性梯度 1600 -> 2100 m/s，在 2000 m 偏移距处产生 ~1.5 周期延迟 (@12 Hz)，用于验证抗周期跳跃；
   - --mode easy: gaussian_filter(vp_true, sigma=6.0)，用于快速连通性验证。
3. 核心对比组（5 组端到端消融）：
   - grid_l2         : Stage 1 像素网格 + L2 (30 炮稀疏, offset >= 600 m)
   - cnn_l2          : Stage 1 CNN + L2 (30 炮稀疏, offset >= 600 m)
   - cnn_ws_duot     : Stage 1 CNN + WS-dUOT (30 炮稀疏, offset >= 600 m)
   - stage2_baseline : 接续 cnn_ws_duot，12->18->24 Hz，保持 30 炮稀疏，无照明补偿，无深度缩放
   - stage2_proposed : 接续 cnn_ws_duot，12->18->24 Hz，加密至 60 炮 + 有界波场照明补偿 + 平滑深度缩放
4. 硬件加速：
   - 针对 A10 (23 GB) 优化：BATCH=30, checkpoint_segments=8, WS-dUOT chunk_size=512，支持双卡并行 (--device both)。
"""

import argparse
import concurrent.futures
import datetime
import fcntl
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
from run_sc_wsuot_ablation import ScaledGrid
from ADFWI.propagator.gradient_process import GradProcessor

small = imaging.small

# ---------- 基准配置 ----------
NX, NZ = 240, 48
DX, DZ = 12.5, 12.5
DT = 0.0015
TOTAL_TIME_S = 2.4
NT = round(TOTAL_TIME_S / DT) + 1  # 1601
NABC = 32
ACQ_Z = 2  # 25 m
SOURCE_F0 = 15.0
SOURCE_DELAY = 0.20
VP_BOUND = (1400.0, 3200.0)
INTERFACE_Z_M = 250.0
INTERFACE_ROW = round(INTERFACE_Z_M / DZ)  # 20

BANDS = (12, 18, 24)
STAGE1_OFFSET_MIN_M = 600.0
STAGE1_UPDATES = 80
STAGE2_SCHEDULE = ((12, 30), (18, 40), (24, 50))

BATCH = 30
CHECKPOINT_SEGMENTS = 8
WS_CONFIG = dict(
    frequencies=(6.0, 9.0, 12.0),
    J=6,
    epsilon=0.0036,
    rho=0.09,
    time_bin=12,
    chunk_size=512,
    max_iter=256,
    tolerance=1e-5,
    amplitude_floor=1e-6,
)

STAGE1_TARGET_STEP_M_S = 10.0
GRID_STAGE1_LR = 10.0
STAGE2_LR_START = 8.0
STAGE2_LR_END = 2.0
ADAM_EPS = 1e-12
TV_RATIO = 0.0125

STAGE1_CASES = ("grid_l2", "cnn_l2", "cnn_ws_duot")
STAGE2_CASES = ("stage2_baseline", "stage2_proposed")
ALL_CASES = STAGE1_CASES + STAGE2_CASES
CASE_LABELS = {
    "grid_l2": "Grid + L2 (S1)",
    "cnn_l2": "CNN + L2 (S1)",
    "cnn_ws_duot": "CNN + WS-dUOT (S1)",
    "stage2_baseline": "S2 Baseline (30 shots, no illum)",
    "stage2_proposed": "S2 Proposed (60 shots + illum + depth)",
}

DEFAULT_ROOT_BASE = SCRIPT_DIR / "data" / "s2_fast_benchmark"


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


def s2_fast_grid(hard_init: bool = True):
    """构建 3000 m x 600 m 大偏移距快速验证基准模型（含 60 炮全集及 30 炮稀疏索引）。"""
    x = DX * np.arange(NX)
    z = DZ * np.arange(NZ)
    zz, xx = np.meshgrid(z, x, indexing="ij")

    # 60 炮加密全集 (50 m 间距)，偶数索引构成 30 炮稀疏子集 (100 m 间距)
    sx_dense = np.arange(25.0, 2976.0, 50.0)   # 60 shots: 25, 75, ..., 2975 m
    sparse_idx = np.arange(0, len(sx_dense), 2)  # 30 shots: 25, 125, ..., 2925 m
    rx = np.arange(0.0, 2976.0, 25.0)          # 120 receivers: 0, 25, ..., 2975 m

    source_x = np.rint(sx_dense / DX).astype(int)
    receiver_x = np.rint(rx / DX).astype(int)
    np.testing.assert_array_equal(x[source_x], sx_dense)
    np.testing.assert_array_equal(x[receiver_x], rx)

    # 真值速度：上层 1900 m/s，下层 2500 -> 2800 m/s 缓正梯度
    lower = 2500.0 + 300.0 * np.clip((zz - INTERFACE_Z_M) / (z[-1] - INTERFACE_Z_M), 0.0, 1.0)
    truth = np.where(zz < INTERFACE_Z_M, 1900.0, lower)
    truth[zz == INTERFACE_Z_M] = (0.5 / 1900.0**2 + 0.5 / 2500.0**2) ** -0.5

    # 界面下方温和椭圆高速异常体 (+250 m/s)
    anomaly = ((zz - 350.0) / 62.5) ** 2 + ((xx - 1550.0) / 150.0) ** 2 <= 1.0
    truth[anomaly] += 250.0

    if hard_init:
        initial = 1600.0 + 500.0 * np.clip(zz / z[-1], 0.0, 1.0)
    else:
        initial = gaussian_filter(truth, sigma=6.0)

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
        stage1_offset_min_m=STAGE1_OFFSET_MIN_M,
        hard_init=bool(hard_init),
        shots_sparse=int(len(sparse_idx)),
        shots_dense=int(len(sx_dense)),
        receivers=int(len(rx)),
        bands=list(BANDS),
        stage2_schedule=[list(x) for x in STAGE2_SCHEDULE],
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
    """按炮索引提取观测子集，同时保证不改变原字典。"""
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
    """分批无梯度正演，返回 [炮, 时间, 道] 压力数组。"""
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
    """各向异性平滑 TV 正则项（保护水平层界面，压制网格噪点）。"""
    gx = vp[:, 1:] - vp[:, :-1]
    gz = vp[1:, :] - vp[:-1, :]
    gx_c = gx[:-1, :]
    gz_c = gz[:, :-1]
    mag = torch.sqrt(alpha_x * gx_c.square() + alpha_z * gz_c.square() + delta**2) - delta
    return mag.sum() / 1000.0


def first_arrival_qc(p_obs: np.ndarray, p_syn: np.ndarray, offset_m: np.ndarray,
                     dt: float, peak_hz: float, min_offset: float = 1250.0) -> dict:
    """评估大偏移距折射首波走时残差与半周期未解决率（检验周期跳跃）。"""
    half_cycle = 0.5 / peak_hz
    mask = offset_m >= min_offset
    lags_ms = []
    max_shift = int(round(0.35 / dt))
    for s, r in np.argwhere(mask):
        obs_tr = p_obs[s, :, r]
        syn_tr = p_syn[s, :, r]
        # 截取前 1.6 s（聚焦初至及首波包络）
        n_win = min(len(obs_tr), int(round(1.6 / dt)))
        a = obs_tr[:n_win]
        b = syn_tr[:n_win]
        if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
            continue
        xc = correlate(b, a, mode="full")
        mid = n_win - 1
        lo = max(0, mid - max_shift)
        hi = min(len(xc), mid + max_shift + 1)
        lag = (lo + int(np.argmax(xc[lo:hi])) - mid) * dt
        lags_ms.append(abs(lag) * 1000.0)
    arr = np.asarray(lags_ms, dtype=np.float64)
    if arr.size == 0:
        return dict(count=0, median_abs_lag_ms=0.0, unresolved_pct=0.0, half_cycle_ms=half_cycle * 1000.0)
    return dict(
        count=int(arr.size),
        median_abs_lag_ms=float(np.median(arr)),
        p90_abs_lag_ms=float(np.percentile(arr, 90)),
        unresolved_pct=float(100.0 * np.mean(arr >= half_cycle * 1000.0)),
        half_cycle_ms=float(half_cycle * 1000.0),
    )


def evaluate_model(vp: np.ndarray, data: dict, cfg: dict) -> dict:
    """计算全区、核心区、分深度层、250 m 界面跳变及异常体恢复指标。"""
    truth = data["vp_true"]
    anomaly = data["anomaly"]
    x = data["x_m"]
    z = data["z_m"]
    c_lo, c_hi = cfg["center_x_m"]
    core_cols = (x >= c_lo) & (x <= c_hi)

    err = vp - truth
    core_err = err[:, core_cols]
    upper_rows = z < INTERFACE_Z_M
    lower_rows = z >= INTERFACE_Z_M

    # 250 m 界面中位数跳变（核心区排除异常体列）
    profile = np.median(vp[:, core_cols], axis=1)
    true_profile = np.median(truth[:, core_cols], axis=1)
    jump250 = float(profile[INTERFACE_ROW + 2] - profile[INTERFACE_ROW - 2])
    true_jump250 = float(true_profile[INTERFACE_ROW + 2] - true_profile[INTERFACE_ROW - 2])

    # 异常体对比度与 RMSE
    anom_err = err[anomaly]
    host_ring = (
        (((z[:, None] - 350.0) / 100.0) ** 2 + ((x[None, :] - 1550.0) / 220.0) ** 2 <= 1.0)
        & (~anomaly)
        & (z[:, None] >= INTERFACE_Z_M + 25.0)
    )
    anom_contrast = float(vp[anomaly].mean() - vp[host_ring].mean())
    true_contrast = float(truth[anomaly].mean() - truth[host_ring].mean())

    return dict(
        full_rmse=float(small.rms(err)),
        core_rmse=float(small.rms(core_err)),
        upper_0_250_rmse=float(small.rms(err[upper_rows][:, core_cols])),
        lower_250_600_rmse=float(small.rms(err[lower_rows][:, core_cols])),
        lower_250_600_bias=float(err[lower_rows][:, core_cols].mean()),
        anomaly_rmse=float(small.rms(anom_err)),
        anomaly_contrast=anom_contrast,
        true_anomaly_contrast=true_contrast,
        jump250=jump250,
        true_jump250=true_jump250,
    )


def prepare(root: Path, hard_init: bool, device: str):
    """生成 60 炮 3 频段因果观测炮集（自动做回放误差、PML 尾波及初始周期跳跃体检）。"""
    cfg_path = root / "config.json"
    npz_path = root / "data.npz"
    if cfg_path.exists() and npz_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("data_sha256") == sha256_file(npz_path) and cfg.get("hard_init") == hard_init:
            print(f"[prepare] 复用已校验数据集: {root}", flush=True)
            return
    root.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    data, cfg = s2_fast_grid(hard_init=hard_init)

    t0 = time.monotonic()
    _, raw_wavelet = small.wavelet(NT, DT, SOURCE_F0, t0=SOURCE_DELAY)
    print(f"[prepare] 正演生成 60 炮宽频原始记录 ({NX}x{NZ}, nt={NT}) ...", flush=True)
    raw_pressure = forward_pressure_batched(data["vp_true"], data, cfg, raw_wavelet, device, batch=BATCH)

    band_qc = {}
    for high in BANDS:
        sos = butter(4, [6.0, float(high)], fs=1.0 / DT, btype="bandpass", output="sos")
        wav = sosfilt(sos, raw_wavelet).astype(np.float32)
        p_band = sosfilt(sos, raw_pressure, axis=1).astype(np.float32)
        # 抽 4 炮验证因果子波回放精度
        check_idx = np.array([0, 19, 39, 59])
        replay = forward_pressure_batched(data["vp_true"], subset_data(data, check_idx), cfg, wav, device, batch=4)
        rel_err = float(small.rms(replay - p_band[check_idx]) / small.rms(p_band[check_idx]))
        if rel_err >= 1e-4:
            raise RuntimeError(f"6-{high} Hz 因果回放误差过大: {rel_err:.3e}")

        spec = np.abs(np.fft.rfft(wav, 4096)) ** 2
        freq = np.fft.rfftfreq(4096, DT)
        f99 = float(freq[np.searchsorted(np.cumsum(spec), 0.99 * spec.sum())])
        peak_hz = float(freq[int(np.argmax(spec))])
        band_qc[str(high)] = dict(
            replay_relative_error=rel_err,
            f99_hz=f99,
            source_peak_hz=peak_hz,
            min_ppw=float(1900.0 / (f99 * DX)),
        )
        data[f"p_{high}"] = p_band
        data[f"wavelet_{high}"] = wav
        print(f"[prepare] 6-{high} Hz: replay_err={rel_err:.2e}, peak={peak_hz:.1f} Hz, f99={f99:.1f} Hz, min_ppw={band_qc[str(high)]['min_ppw']:.2f}", flush=True)

    # 按 24 Hz 全炮集 RMS 统一归一化增益
    gain = float(1.0 / small.rms(data[f"p_{BANDS[-1]}"]))
    for high in BANDS:
        data[f"p_{high}"] = (data[f"p_{high}"] * gain).astype(np.float32)
        data[f"wavelet_{high}"] = (data[f"wavelet_{high}"] * gain).astype(np.float32)

    # PML 尾波衰减检查（最高速度均匀模型，抽 4 炮）
    check_idx = np.array([0, 19, 39, 59])
    uniform_vp = np.full_like(data["vp_true"], VP_BOUND[1])
    p_uni = forward_pressure_batched(uniform_vp, subset_data(data, check_idx), cfg, data[f"wavelet_{BANDS[-1]}"], device, batch=4)
    early_rms = float(small.rms(p_uni[:, :NT // 2]))
    late_rms = float(small.rms(p_uni[:, -100:]))
    tail_ratio = late_rms / max(early_rms, 1e-30)

    # 初始模型 12 Hz 周期跳跃体检（在 30 炮稀疏集上）
    sparse_sub = subset_data(data, data["sparse_shot_idx"])
    p_init_12 = forward_pressure_batched(data["vp_init"], sparse_sub, cfg, data["wavelet_12"], device, batch=BATCH)
    init_qc = first_arrival_qc(sparse_sub["p_12"], p_init_12, sparse_sub["offset_m"], DT, band_qc["12"]["source_peak_hz"])
    init_metrics = evaluate_model(data["vp_init"], data, cfg)

    save_npz(npz_path, **data)
    cfg.update(
        created_utc=now_utc(),
        gain=gain,
        bands_qc=band_qc,
        pml_qc=dict(early_rms=early_rms, late_rms=late_rms, tail_ratio=tail_ratio, cfl_axial=VP_BOUND[1] * DT / DX),
        initial_arrival_qc=init_qc,
        initial_model_metrics=init_metrics,
        data_sha256=sha256_file(npz_path),
        prepare_seconds=time.monotonic() - t0,
    )
    save_json(cfg_path, cfg)
    print(
        f"[prepare] 完成 ({cfg['prepare_seconds']:.1f}s) | PML tail={tail_ratio:.2e} | "
        f"Init Core RMSE={init_metrics['core_rmse']:.1f} m/s | "
        f"长偏移首波中位时差={init_qc['median_abs_lag_ms']:.1f} ms (未解决率 {init_qc['unresolved_pct']:.1f}%)",
        flush=True,
    )


def load_dataset(root: Path):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    with np.load(root / "data.npz") as arc:
        data = {k: arc[k] for k in arc.files}
    return data, cfg


class Stage1Trainer:
    """Stage 1（6-12 Hz，30 炮稀疏集，大偏移距掩码 offset >= 600 m）。"""

    def __init__(self, case: str, data_sparse: dict, cfg: dict, device: str, batch: int = BATCH):
        self.case = case
        self.data = data_sparse
        self.cfg = cfg
        self.device = device
        self.use_cnn = case.startswith("cnn_")
        self.use_ws = case.endswith("ws_duot")

        torch.manual_seed(small.SEED)
        np.random.seed(small.SEED)

        vp_init = data_sparse["vp_init"].copy()
        self.network = wide.make_network(vp_init.shape, device) if self.use_cnn else None
        self.model = imaging.make_model(vp_init, data_sparse["rho"], cfg, device, network=self.network, trainable=True)
        self.survey = imaging.make_survey(data_sparse, cfg, data_sparse["wavelet_12"])
        self.prop = imaging.make_propagator(self.model, self.survey, device, config=cfg)
        self.prop.record_velocity = False

        self.obs = torch.as_tensor(data_sparse["p_12"], device=device)
        mask_all = data_sparse["offset_m"] >= cfg["stage1_offset_min_m"]
        self.batches = []
        n_shots = len(data_sparse["source_x"])
        for start in range(0, n_shots, batch):
            ids = np.arange(start, min(n_shots, start + batch))
            m = mask_all[ids]
            m_t = torch.as_tensor(m[:, None, :], device=device)
            if self.use_ws:
                loss = imaging.Misfit_WS_dUOT(
                    cfg["dt_s"], **WS_CONFIG, cache_observed=True,
                    trace_normalize=False, normalize_mass=False, trace_mask=m,
                )
            else:
                loss = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
            self.batches.append((ids, m_t, self.obs[ids], loss))

    def data_gradient(self):
        self.model.zero_grad(set_to_none=True)
        g_vp = torch.zeros_like(self.model.vp)
        objective, max_res, max_it = 0.0, 0.0, 0
        for ids, m_t, target, loss in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=CHECKPOINT_SEGMENTS)
            self.model.vp.retain_grad()
            syn = fields["p"]
            if self.use_ws:
                val = loss.forward(syn, target)
            else:
                val = loss.forward(syn * m_t, target * m_t)
            if not torch.isfinite(val):
                raise RuntimeError(f"[{self.case}] Stage 1 失配非有限")
            val.backward()
            g_vp += self.model.vp.grad.detach()
            objective += float(val.detach())
            if hasattr(loss, "last_residual") and loss.last_residual is not None:
                max_res = max(max_res, float(loss.last_residual))
                max_it = max(max_it, int(loss.last_iterations or 0))
        if not torch.isfinite(g_vp).all():
            raise RuntimeError(f"[{self.case}] Stage 1 Vp 梯度非有限")
        return objective, g_vp.cpu().numpy(), dict(max_residual_s2=max_res, max_iterations=max_it)

    def step(self, optimizer):
        before = self.model.get_model("vp").copy()
        obj, g_vp, sk = self.data_gradient()
        optimizer.step()
        if not self.use_cnn:
            with torch.no_grad():
                self.model.vp.clamp_(VP_BOUND[0], VP_BOUND[1])
        self.model.forward()
        after = self.model.get_model("vp").copy()
        return after, obj, float(small.rms(after - before)), sk


def calibrate_cnn_lr(case: str, data_sparse: dict, cfg: dict, device: str) -> dict:
    """标定 CNN 首步 Adam 学习率，使核心区首步更新 RMS 对齐至 10.0 m/s (±1.5 m/s)。"""
    trainer = Stage1Trainer(case, data_sparse, cfg, device=device, batch=BATCH)
    obj, _, sk = trainer.data_gradient()
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    saved = [p.detach().clone() for p in params]
    saved_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    x = data_sparse["x_m"]
    core_cols = (x >= cfg["center_x_m"][0]) & (x <= cfg["center_x_m"][1])
    vp0 = trainer.model.get_model("vp").copy()

    lr = 1e-4
    trials = []
    for _ in range(6):
        with torch.no_grad():
            for p, s, g in zip(params, saved, saved_grads):
                p.copy_(s)
                p.grad = None if g is None else g.clone()
        opt = torch.optim.Adam(params, lr=lr, eps=ADAM_EPS)
        opt.step()
        trainer.model.forward()
        vp1 = trainer.model.get_model("vp").copy()
        rms = float(small.rms((vp1 - vp0)[:, core_cols]))
        trials.append(dict(lr=lr, core_rms_m_s=rms))
        if abs(rms - STAGE1_TARGET_STEP_M_S) <= 1.5:
            break
        lr = lr * (STAGE1_TARGET_STEP_M_S / max(rms, 1e-6))
    del trainer
    return dict(case=case, lr=lr, initial_objective=obj, trials=trials, sinkhorn=sk)


class Stage2BandTrainer:
    """Stage 2 单频段训练器（支持炮集加密、有界波场照明补偿、平滑深度缩放及 TV 正则）。"""

    def __init__(self, vp_start: np.ndarray, data_band: dict, cfg: dict, high_hz: int,
                 use_illumination: bool, use_depth_scale: bool, device: str, batch: int = BATCH):
        self.cfg = cfg
        self.device = device
        self.use_illumination = use_illumination

        z = data_band["z_m"]
        if use_depth_scale:
            # 纯几何平滑深度缩放：地表 1.0 平滑增至底部 2.5（零真值先验）
            scale = (1.0 + 1.5 * np.clip(z / z[-1], 0.0, 1.0))[:, None].astype(np.float32)
        else:
            scale = np.ones((cfg["nz"], 1), dtype=np.float32)

        self.model = ScaledGrid(vp_start, data_band["rho"], cfg, scale, device)
        self.survey = imaging.make_survey(data_band, cfg, data_band[f"wavelet_{high_hz}"])
        self.prop = imaging.make_propagator(self.model, self.survey, device, config=cfg)
        self.prop.record_velocity = False
        self.obs = torch.as_tensor(data_band[f"p_{high_hz}"], device=device)

        n_shots = len(data_band["source_x"])
        self.batches = [np.arange(i, min(n_shots, i + batch)) for i in range(0, n_shots, batch)]
        self.grad_proc = GradProcessor(
            grad_mute=0,
            grad_smooth=0,
            norm_grad=False,
            forw_illumination=True,
            bounded_illumination=True,
            illumination_power=0.5,
            illumination_floor=0.05,
            illumination_max_gain=4.0,
            illumination_span=12,
        ) if use_illumination else None

    def data_gradient(self):
        self.model.zero_grad(set_to_none=True)
        g_vp = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(self.model.vp)
        dt = self.cfg["dt_s"]
        objective = 0.0
        n_total = len(self.obs)
        for ids in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=CHECKPOINT_SEGMENTS)
            self.model.vp.retain_grad()
            # 按炮数均值归一化，保证 30 炮与 60 炮损失量纲一致
            val = 0.5 * dt * (fields["p"] - self.obs[ids]).square().sum() / n_total
            if not torch.isfinite(val):
                raise RuntimeError("Stage 2 失配非有限")
            val.backward()
            g_vp += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(val.detach())
        return g_vp, energy, objective

    def _apply_illumination(self, g_vp: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        if self.grad_proc is None:
            return g_vp
        g_np = g_vp.cpu().numpy()
        e_np = energy.cpu().numpy()
        g_comp = self.grad_proc.forward(self.cfg["nx"], self.cfg["nz"], VP_BOUND[1], g_np.copy(), forw=e_np)
        # 保持补偿后整体梯度范数不变，仅重新分配空间相对权重
        n_orig = float(np.linalg.norm(g_np))
        n_comp = float(np.linalg.norm(g_comp))
        if n_comp > 0:
            g_comp *= (n_orig / n_comp)
        return torch.as_tensor(g_comp, device=self.device, dtype=g_vp.dtype)

    def calibrate_tv(self) -> float:
        gd, energy, _ = self.data_gradient()
        gd = self._apply_illumination(gd, energy)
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

    def step(self, optimizer, tv_coeff: float):
        before = self.model.get_model("vp").copy()
        gd, energy, dval = self.data_gradient()
        gd_eff = self._apply_illumination(gd, energy)

        self.model.forward()
        self.model.vp.retain_grad()
        tv = tv_coeff * smooth_tv_value(self.model.vp)
        tv.backward()
        gt = self.model.vp.grad.detach()

        gtotal = gd_eff + gt
        # 链式法则写入 ScaledGrid 的无量纲参数 u 梯度并投影至物理速度界内
        self.model.u.grad = self.model.scale * gtotal
        optimizer.step()
        with torch.no_grad():
            lo, hi = VP_BOUND
            denom = torch.where(self.model.scale > 0, self.model.scale, torch.ones_like(self.model.scale))
            self.model.u.clamp_((lo - self.model.vp_start) / denom, (hi - self.model.vp_start) / denom)
        self.model.forward()
        after = self.model.get_model("vp").copy()
        return after, dval, float(tv.detach()), float(small.rms(after - before))


def run_stage1_case(root: Path, case: str, device: str, updates: int):
    torch.cuda.set_device(device)
    data, cfg = load_dataset(root)
    data_sparse = subset_data(data, data["sparse_shot_idx"])
    out = root / case
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists() and (out / "final.npz").exists():
        print(f"[{case}] 已完成，跳过", flush=True)
        return

    if case.startswith("cnn_"):
        cal = calibrate_cnn_lr(case, data_sparse, cfg, device)
        lr = cal["lr"]
        save_json(out / "lr_calibration.json", cal)
    else:
        lr = GRID_STAGE1_LR

    trainer = Stage1Trainer(case, data_sparse, cfg, device=device, batch=BATCH)
    optimizer = torch.optim.Adam(trainer.model.parameters(), lr=lr, eps=ADAM_EPS)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(updates // 2, 1), gamma=0.75)

    history = []
    t_all = time.monotonic()
    print(f"[{case}] 启动 Stage 1 ({updates} 轮, lr={lr:.3e}, 30 炮, offset>=600 m, {device})", flush=True)
    vp = data["vp_init"].copy()
    for step in range(1, updates + 1):
        t0 = time.monotonic()
        vp, obj, dv_rms, sk = trainer.step(optimizer)
        scheduler.step()
        torch.cuda.synchronize(device)
        dt_s = time.monotonic() - t0
        m = evaluate_model(vp, data, cfg)
        history.append(dict(update=step, loss=obj, delta_vp_rms=dv_rms, seconds=dt_s, model=m))
        if step == 1 or step % 10 == 0 or step == updates:
            print(
                f"[{case}] {step:3d}/{updates} loss={obj:.4g} Core={m['core_rmse']:.1f} "
                f"Up={m['upper_0_250_rmse']:.1f} Low={m['lower_250_600_rmse']:.1f} "
                f"Anom={m['anomaly_rmse']:.1f} J250={m['jump250']:+.1f} dt={dt_s:.2f}s",
                flush=True,
            )

    p_syn_12 = forward_pressure_batched(vp, data_sparse, cfg, data["wavelet_12"], device, batch=BATCH)
    arr_qc = first_arrival_qc(data_sparse["p_12"], p_syn_12, data_sparse["offset_m"], DT, cfg["bands_qc"]["12"]["source_peak_hz"])
    final_m = evaluate_model(vp, data, cfg)
    final_m.update(arrival_qc=arr_qc, wall_seconds=time.monotonic() - t_all, updates=updates, lr=lr, device=device)

    save_npz(out / "final.npz", vp=vp)
    save_json(out / "history.json", dict(updates=history))
    save_json(out / "metrics.json", final_m)
    del trainer, optimizer, scheduler
    torch.cuda.empty_cache()


def run_stage2_case(root: Path, case: str, device: str, schedule):
    torch.cuda.set_device(device)
    data, cfg = load_dataset(root)
    out = root / case
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists() and (out / "final.npz").exists():
        print(f"[{case}] 已完成，跳过", flush=True)
        return

    s1_npz = root / "cnn_ws_duot" / "final.npz"
    if not s1_npz.exists():
        raise RuntimeError(f"[{case}] 需要先完成 cnn_ws_duot Stage 1")
    with np.load(s1_npz) as arc:
        vp = arc["vp"].copy()

    proposed = (case == "stage2_proposed")
    data_s2 = data if proposed else subset_data(data, data["sparse_shot_idx"])
    shots_label = f"{len(data_s2['source_x'])} 炮"

    total_budget = sum(u for _, u in schedule)
    done_steps = 0
    history = []
    t_all = time.monotonic()
    print(f"[{case}] 启动 Stage 2 (schedule={schedule}, {shots_label}, illum={proposed}, depth_scale={proposed}, {device})", flush=True)

    for high_hz, n_updates in schedule:
        trainer = Stage2BandTrainer(
            vp, data_s2, cfg, high_hz=high_hz,
            use_illumination=proposed, use_depth_scale=proposed,
            device=device, batch=BATCH,
        )
        tv_coeff = trainer.calibrate_tv()
        opt = torch.optim.Adam(trainer.model.parameters(), lr=STAGE2_LR_START, eps=ADAM_EPS)

        def lr_mult(step, offset=done_steps):
            frac = (offset + step) / max(total_budget - 1, 1)
            lr_val = STAGE2_LR_END + 0.5 * (STAGE2_LR_START - STAGE2_LR_END) * (1.0 + math.cos(math.pi * frac))
            return lr_val / STAGE2_LR_START

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
        for step in range(1, n_updates + 1):
            t0 = time.monotonic()
            vp, dval, tval, dv_rms = trainer.step(opt, tv_coeff)
            sched.step()
            torch.cuda.synchronize(device)
            dt_s = time.monotonic() - t0
            m = evaluate_model(vp, data, cfg)
            done_steps += 1
            history.append(dict(
                update=done_steps, band_hz=high_hz, loss_data=dval, loss_tv=tval,
                delta_vp_rms=dv_rms, seconds=dt_s, model=m,
            ))
            if step == 1 or step % 10 == 0 or step == n_updates:
                print(
                    f"[{case}][{high_hz}Hz] {step:2d}/{n_updates} data={dval:.4g} Core={m['core_rmse']:.1f} "
                    f"Up={m['upper_0_250_rmse']:.1f} Low={m['lower_250_600_rmse']:.1f} "
                    f"Anom={m['anomaly_rmse']:.1f} Cont={m['anomaly_contrast']:+.1f} J250={m['jump250']:+.1f} dt={dt_s:.2f}s",
                    flush=True,
                )
        del trainer, opt, sched
        torch.cuda.empty_cache()

    data_sparse = subset_data(data, data["sparse_shot_idx"])
    p_syn_12 = forward_pressure_batched(vp, data_sparse, cfg, data["wavelet_12"], device, batch=BATCH)
    arr_qc = first_arrival_qc(data_sparse["p_12"], p_syn_12, data_sparse["offset_m"], DT, cfg["bands_qc"]["12"]["source_peak_hz"])
    final_m = evaluate_model(vp, data, cfg)
    final_m.update(
        arrival_qc=arr_qc,
        wall_seconds=time.monotonic() - t_all,
        updates=done_steps,
        shots=len(data_s2["source_x"]),
        use_illumination=proposed,
        use_depth_scale=proposed,
        device=device,
    )
    save_npz(out / "final.npz", vp=vp)
    save_json(out / "history.json", dict(updates=history))
    save_json(out / "metrics.json", final_m)


def preflight(root: Path, device: str):
    """快速显存、耗时与梯度等价性体检（单步测满配 BATCH=30 与 60 炮 Stage 2）。"""
    torch.cuda.set_device(device)
    data, cfg = load_dataset(root)
    data_sparse = subset_data(data, data["sparse_shot_idx"])
    total_mem = torch.cuda.get_device_properties(device).total_memory

    results = {}
    # 1. Stage 1: cnn_ws_duot (30 炮，BATCH=30 vs BATCH=10 等价性 + 峰值显存 + 单步耗时)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tr_ref = Stage1Trainer("cnn_ws_duot", data_sparse, cfg, device=device, batch=10)
    o_ref, g_ref, _ = tr_ref.data_gradient()
    del tr_ref

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tr_full = Stage1Trainer("cnn_ws_duot", data_sparse, cfg, device=device, batch=BATCH)
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    o_full, g_full, sk = tr_full.data_gradient()
    torch.cuda.synchronize(device)
    s1_ws_sec = time.monotonic() - t0
    s1_ws_res = int(torch.cuda.max_memory_reserved(device))
    s1_ws_alloc = int(torch.cuda.max_memory_allocated(device))
    del tr_full

    obj_rel = abs(o_full - o_ref) / max(abs(o_ref), 1e-30)
    grad_rel = float(np.linalg.norm((g_full - g_ref).astype(np.float64)) / max(np.linalg.norm(g_ref.astype(np.float64)), 1e-30))
    results["stage1_cnn_ws_duot_30shots"] = dict(
        step_seconds=s1_ws_sec,
        peak_allocated_gb=s1_ws_alloc / (1024**3),
        peak_reserved_gb=s1_ws_res / (1024**3),
        obj_rel_diff=obj_rel,
        grad_rel_l2=grad_rel,
        sinkhorn=sk,
        passed=bool(obj_rel < 1e-3 and grad_rel < 1e-3 and s1_ws_res < 0.85 * total_mem),
    )

    # 2. Stage 1: cnn_l2 (30 炮单步耗时与显存)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tr_l2 = Stage1Trainer("cnn_l2", data_sparse, cfg, device=device, batch=BATCH)
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    tr_l2.data_gradient()
    torch.cuda.synchronize(device)
    s1_l2_sec = time.monotonic() - t0
    s1_l2_res = int(torch.cuda.max_memory_reserved(device))
    del tr_l2
    results["stage1_cnn_l2_30shots"] = dict(
        step_seconds=s1_l2_sec,
        peak_reserved_gb=s1_l2_res / (1024**3),
        passed=bool(s1_l2_res < 0.85 * total_mem),
    )

    # 3. Stage 2 Proposed (60 炮加密 + 有界照明补偿，BATCH=30 分 2 批，单步耗时与显存)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tr_s2 = Stage2BandTrainer(
        data["vp_init"], data, cfg, high_hz=24,
        use_illumination=True, use_depth_scale=True,
        device=device, batch=BATCH,
    )
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    gd, en, _ = tr_s2.data_gradient()
    _ = tr_s2._apply_illumination(gd, en)
    torch.cuda.synchronize(device)
    s2_dense_sec = time.monotonic() - t0
    s2_dense_res = int(torch.cuda.max_memory_reserved(device))
    s2_dense_alloc = int(torch.cuda.max_memory_allocated(device))
    del tr_s2
    results["stage2_proposed_60shots"] = dict(
        step_seconds=s2_dense_sec,
        peak_allocated_gb=s2_dense_alloc / (1024**3),
        peak_reserved_gb=s2_dense_res / (1024**3),
        passed=bool(s2_dense_res < 0.85 * total_mem),
    )

    # 预估全套 5 组在双卡并行下的总耗时
    est_s1_wall = max(STAGE1_UPDATES * s1_ws_sec, STAGE1_UPDATES * 2 * s1_l2_sec)
    est_s2_wall = sum(u for _, u in STAGE2_SCHEDULE) * s2_dense_sec
    all_ok = all(v["passed"] for v in results.values())
    payload = dict(
        created_utc=now_utc(),
        device=device,
        batch=BATCH,
        checkpoint_segments=CHECKPOINT_SEGMENTS,
        chunk_size=WS_CONFIG["chunk_size"],
        estimated_dual_gpu_total_minutes=(est_s1_wall + est_s2_wall) / 60.0,
        passed=all_ok,
        checks=results,
    )
    save_json(root / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    if not all_ok:
        raise RuntimeError("Preflight 未通过，请检查 preflight.json")


def make_report(root: Path):
    """汇总所有已完成算例的定量指标与三张可视化对比图。"""
    data, cfg = load_dataset(root)
    vp_true = data["vp_true"]
    vp_init = data["vp_init"]
    x_m, z_m = data["x_m"], data["z_m"]

    rows = []
    summary = dict(updated_utc=now_utc(), initial=cfg["initial_model_metrics"], cases={})
    init_m = cfg["initial_model_metrics"]
    init_q = cfg["initial_arrival_qc"]
    rows.append(
        f"| Initial | {init_m['core_rmse']:.1f} | {init_m['upper_0_250_rmse']:.1f} | "
        f"{init_m['lower_250_600_rmse']:.1f} ({init_m['lower_250_600_bias']:+.1f}) | "
        f"{init_m['anomaly_rmse']:.1f} ({init_m['anomaly_contrast']:+.1f}) | "
        f"{init_m['jump250']:+.1f} | {init_q['median_abs_lag_ms']:.1f} ms ({init_q['unresolved_pct']:.1f}%) | - |"
    )

    completed_vps = [("True Vp", vp_true), ("Initial", vp_init)]
    for case in ALL_CASES:
        m_path = root / case / "metrics.json"
        v_path = root / case / "final.npz"
        if not (m_path.exists() and v_path.exists()):
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        summary["cases"][case] = m
        q = m["arrival_qc"]
        rows.append(
            f"| {case} | {m['core_rmse']:.1f} | {m['upper_0_250_rmse']:.1f} | "
            f"{m['lower_250_600_rmse']:.1f} ({m['lower_250_600_bias']:+.1f}) | "
            f"{m['anomaly_rmse']:.1f} ({m['anomaly_contrast']:+.1f}) | "
            f"{m['jump250']:+.1f} | {q['median_abs_lag_ms']:.1f} ms ({q['unresolved_pct']:.1f}%) | "
            f"{m['wall_seconds'] / 60.0:.1f} min |"
        )
        with np.load(v_path) as arc:
            completed_vps.append((CASE_LABELS[case], arc["vp"]))

    header = [
        f"True 250 m interface jump: {init_m['true_jump250']:+.1f} m/s | True anomaly contrast: {init_m['true_anomaly_contrast']:+.1f} m/s\n",
        "| Case | Core RMSE | 0-250 m RMSE | 250-600 m RMSE (Bias) | Anomaly RMSE (Contrast) | Jump250 | Long-Offset Lag (Unres) | Wall Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    (root / "comparison_table.md").write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    save_json(root / "comparison_summary.json", summary)

    # 1. 速度与残差对比图
    ncols = len(completed_vps)
    fig, axes = plt.subplots(2, ncols, figsize=(3.6 * ncols, 5.4), sharex=True, sharey=True)
    extent = [float(x_m[0]), float(x_m[-1]), float(z_m[-1]), float(z_m[0])]
    res_lim = max(float(np.abs(vp - vp_true).max()) for _, vp in completed_vps[1:]) if ncols > 1 else 500.0
    for idx, (label, vp) in enumerate(completed_vps):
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

    # 2. 穿过异常体中心 (x=1550 m) 的垂向速度剖面图
    col_anom = int(np.argmin(np.abs(x_m - 1550.0)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(vp_true[:, col_anom], z_m, "k-", lw=2.2, label="True Vp")
    ax.plot(vp_init[:, col_anom], z_m, "k--", lw=1.4, label="Initial")
    for label, vp in completed_vps[2:]:
        ax.plot(vp[:, col_anom], z_m, lw=1.6, label=label)
    ax.invert_yaxis()
    ax.set_xlabel("Vp (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Vertical Vp Profile at x = 1550 m (Through Anomaly)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(root / "center_profiles.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. 收敛曲线图
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for case in ALL_CASES:
        h_path = root / case / "history.json"
        if not h_path.exists():
            continue
        hist = json.loads(h_path.read_text(encoding="utf-8"))["updates"]
        xs = [h["update"] for h in hist]
        axes[0].plot(xs, [h["model"]["core_rmse"] for h in hist], label=CASE_LABELS[case])
        axes[1].plot(xs, [h["model"]["anomaly_rmse"] for h in hist], label=CASE_LABELS[case])
        axes[2].plot(xs, [h["model"]["jump250"] for h in hist], label=CASE_LABELS[case])
    for ax, title in zip(axes, ("Core RMSE (m/s)", "Anomaly RMSE (m/s)", "250 m Interface Jump (m/s)")):
        ax.set_title(title)
        ax.set_xlabel("Update")
        ax.grid(True, alpha=0.3)
    axes[2].axhline(init_m["true_jump250"], color="k", ls="--", lw=1.0, label="True Jump")
    axes[0].legend(fontsize=7.5)
    fig.savefig(root / "comparison_history.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] 已生成对比表与图像: {root / 'comparison_table.md'}", flush=True)


def run_benchmark(root: Path, devices: list, stage1_updates: int, schedule):
    """按依赖顺序调度 5 组消融实验：先并行跑 Stage 1 三组，再并行跑 Stage 2 两组。"""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(root / "run_status.json", dict(state="running", utc=now_utc(), devices=devices, cases=list(ALL_CASES)))

        if len(devices) >= 2:
            ctx = multiprocessing.get_context("spawn")
            # Phase A: Stage 1 (cnn_ws_duot 优先分配给 gpu0，grid_l2 和 cnn_l2 排在 gpu1)
            with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                f_ws = pool.submit(run_stage1_case, root, "cnn_ws_duot", devices[0], stage1_updates)
                f_grid = pool.submit(run_stage1_case, root, "grid_l2", devices[1], stage1_updates)
                f_grid.result()
                f_cl2 = pool.submit(run_stage1_case, root, "cnn_l2", devices[1], stage1_updates)
                f_ws.result()
                f_cl2.result()
            make_report(root)
            # Phase B: Stage 2 (stage2_proposed 和 stage2_baseline 双卡同时跑)
            with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                f_prop = pool.submit(run_stage2_case, root, "stage2_proposed", devices[0], schedule)
                f_base = pool.submit(run_stage2_case, root, "stage2_baseline", devices[1], schedule)
                f_prop.result()
                f_base.result()
        else:
            dev = devices[0]
            for c in ("cnn_ws_duot", "grid_l2", "cnn_l2"):
                run_stage1_case(root, c, dev, stage1_updates)
                make_report(root)
            for c in ("stage2_proposed", "stage2_baseline"):
                run_stage2_case(root, c, dev, schedule)
                make_report(root)

        make_report(root)
        save_json(root / "run_status.json", dict(state="completed", utc=now_utc(), devices=devices, cases=list(ALL_CASES)))
        print(f"S2_FAST_BENCHMARK_COMPLETED: {root / 'comparison_table.md'}", flush=True)


def parse_devices(dev_arg: str) -> list:
    if dev_arg == "both":
        if torch.cuda.device_count() < 2:
            raise RuntimeError(f"--device both 需要至少 2 张 GPU，当前检测到 {torch.cuda.device_count()} 张")
        return ["cuda:0", "cuda:1"]
    return [d.strip() for d in dev_arg.split(",") if d.strip()]


def main():
    parser = argparse.ArgumentParser(description="S2-Fast 大偏移距 + 炮集加密 + 照明补偿综合基准测试")
    parser.add_argument("action", choices=("prepare", "preflight", "run", "report", "all"))
    parser.add_argument("--mode", choices=("hard", "easy"), default="hard", help="hard=线性梯度抗周期跳跃; easy=高斯平滑连通性检查")
    parser.add_argument("--root", type=Path, default=None, help="输出目录（默认 data/s2_fast_benchmark/<mode>）")
    parser.add_argument("--device", default="both", help="如 cuda:0, cuda:1, 或 both")
    parser.add_argument("--stage1-updates", type=int, default=STAGE1_UPDATES)
    parser.add_argument("--smoke", action="store_true", help="快速冒烟测试（Stage 1 跑 5 轮，Stage 2 每频段跑 3 轮）")
    args = parser.parse_args()

    root = args.root or (DEFAULT_ROOT_BASE / args.mode)
    hard_init = (args.mode == "hard")
    devices = parse_devices(args.device)
    s1_updates = 5 if args.smoke else args.stage1_updates
    schedule = ((12, 3), (18, 3), (24, 3)) if args.smoke else STAGE2_SCHEDULE

    if args.action in ("prepare", "all"):
        prepare(root, hard_init=hard_init, device=devices[0])
    if args.action in ("preflight", "all"):
        preflight(root, device=devices[0])
    if args.action in ("run", "all"):
        run_benchmark(root, devices=devices, stage1_updates=s1_updates, schedule=schedule)
    if args.action == "report":
        make_report(root)


if __name__ == "__main__":
    main()
