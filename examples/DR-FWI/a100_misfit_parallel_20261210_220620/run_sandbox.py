"""独立 25 m Marmousi 声学失配实验。速度为 m/s，压力记录排列为 [炮, 时间, 道]。"""

import gc
import hashlib
import json
import math
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
import traceback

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
BATCH_OPTIONS = CONFIG["optimization"]["batch_size_checkpoint_segments"]
ARMS = CONFIG["arms"]
HYBRID = "ws_rho040_l2_15pct"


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


def acquisition():
    """返回炮检索引，训练在前、留出在后，坐标原点为模型左上角。"""
    acq = CONFIG["acquisition"]
    dx = CONFIG["model"]["dx_m"]
    start, stop, spacing = acq["train_x_m"]
    train_m = np.arange(start, stop + 1, spacing)
    holdout_m = np.array(acq["holdout_x_m"])
    coordinates_m = np.concatenate((train_m, holdout_m))
    indices = coordinates_m / dx
    receivers = np.arange(*acq["receiver_grid_start_stop_step"])
    if (len(train_m), len(holdout_m), len(receivers)) != (15, 3, 151):
        raise ValueError("炮检数量与实验定义不符")
    if np.intersect1d(train_m, holdout_m).size or np.any(indices != indices.astype(int)):
        raise ValueError("炮位重复或没有落在网格节点上")
    return dict(source_x_train=indices[:len(train_m)].astype(int),
                source_x_holdout=indices[len(train_m):].astype(int),
                source_x=indices.astype(int), receiver_x=receivers,
                source_z=np.full(len(indices), acq["source_z_idx"]),
                receiver_z=np.full(len(receivers), acq["receiver_z_idx"]))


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


def prepare():
    """冻结几何、模型、子波、64 格参考炮集与两项无梯度诊断。"""
    if os.environ.get("SANDBOX_RESUME_FROZEN") == "1":
        return resume_preparation()
    model, provenance, fit = load_model()
    geom = acquisition()
    ntrain = len(geom["source_x_train"])
    np.savez(FROZEN / "models_and_geometry.npz", **model, **geom)
    manifest = dict(model_sources=provenance, initial_fit=fit, data="models_and_geometry.npz",
                    shape_zx=list(model["vp_true"].shape), water_rows=CONFIG["model"]["water_rows"],
                    water_velocity_m_s=CONFIG["model"]["water_velocity_m_s"],
                    physical_extent_zx_m=[float(model["z_m"][-1]), float(model["x_m"][-1])],
                    acquisition=dict(source_x_train=geom["source_x_train"].tolist(),
                                     source_x_holdout=geom["source_x_holdout"].tolist(),
                                     receiver_x=geom["receiver_x"].tolist(),
                                     source_z_idx=int(geom["source_z"][0]), receiver_z_idx=int(geom["receiver_z"][0])),
                    runtime=EFFECTIVE["runtime"])
    save_json(FROZEN / "manifest.json", manifest)

    pml = CONFIG["pml"]
    timing = CONFIG["time"]
    cfl_attempts = []
    for dt_s in (timing["preferred_dt_s"], timing["fallback_dt_s"]):
        nt = round(timing["record_end_s"] / dt_s) + 1
        cfl = check_cfl(dt_s, float(model["vp_true"].max()))
        cfl_attempts.append(dict(dt_s=dt_s, nt=nt, **cfl))
        if not cfl["passed"]:
            continue
        t_s, pulse, spectral_qc = make_wavelet(dt_s, nt)
        EFFECTIVE.update(dt_s=dt_s, nt=nt, actual_record_end_s=float(t_s[-1]), cfl=cfl,
                         cfl_attempts=cfl_attempts, time_bin=38 if dt_s == timing["preferred_dt_s"] else 50)
        EFFECTIVE["time_bin_s"] = EFFECTIVE["time_bin"] * dt_s
        EFFECTIVE["ws_fwhm_s"] = (2 ** CONFIG["ws_duot"]["J"]) * dt_s
        save_json(RUN / "config.json", CONFIG)
        update_status("generating_reference", dt_s=dt_s, nt=nt, pml_cells=pml["reference_cells"])
        reference_operator = make_operator(model["vp_true"], model["rho"], geom, pulse, pml["reference_cells"])
        try:
            reference = pressure(reference_operator, "参考观测").cpu().numpy()
        except (ValueError, RuntimeError) as exc:
            # 原生 Split-PML 当前没有显式 CFL 检查；只在明确的 CFL 诊断时降步长。
            if dt_s == timing["preferred_dt_s"] and any(tag in str(exc).lower() for tag in ("cfl", "courant")):
                cfl_attempts[-1]["adfwi_cfl_error"] = str(exc)
                continue
            raise
        finally:
            del reference_operator
        break
    else:
        raise ValueError(f"两个时间步长均未通过 CFL 检查: {cfl_attempts}")

    np.savez(FROZEN / "wavelet.npz", t_s=t_s, wavelet=pulse)
    np.savez(FROZEN / "observed_pml64.npz", train=reference[:ntrain], holdout=reference[ntrain:])
    manifest.update(time=dict(dt_s=dt_s, nt=nt, actual_record_end_s=float(t_s[-1]), cfl=cfl,
                              cfl_attempts=cfl_attempts, layout=CONFIG["acquisition"]["pressure_layout"]),
                    wavelet=dict(file="wavelet.npz", **spectral_qc), reference_file="observed_pml64.npz",
                    reference_shape=list(reference.shape), reference_finite=True)
    save_json(FROZEN / "manifest.json", manifest)

    offset_m = np.abs(geom["source_x"][:, None] - geom["receiver_x"][None, :]) * CONFIG["model"]["dx_m"]
    far = offset_m > pml["far_offset_m_exclusive"]
    late = t_s > pml["late_time_s_exclusive"]
    cases = []
    for cells in (pml["preferred_cells"], pml["fallback_cells"]):
        update_status("checking_pml", cells=cells, previous_checks=cases)
        candidate = pressure(make_operator(model["vp_true"], model["rho"], geom, pulse, cells),
                             f"PML {cells} 格").cpu().numpy()
        filename = f"true_pml{cells}.npz"
        np.savez(FROZEN / filename, pressure=candidate)
        errors = pml_error(candidate, reference, far, late)
        cases.append(dict(cells=cells, thickness_m=cells * CONFIG["model"]["dx_m"], file=filename, **errors))
        manifest["pml"] = dict(reference_cells=pml["reference_cells"], reference_velocity_m_s=pml["reference_velocity_m_s"],
                               global_error_limit=pml["global_error_limit"], far_offset_m_exclusive=pml["far_offset_m_exclusive"],
                               late_time_s_exclusive=pml["late_time_s_exclusive"], checks=cases,
                               selected_cells=cells, passed=errors["global_relative_l2"] <= pml["global_error_limit"])
        save_json(FROZEN / "manifest.json", manifest)
        del candidate
        if manifest["pml"]["passed"]:
            break
    EFFECTIVE["pml_cells"] = cells
    save_json(RUN / "config.json", CONFIG)
    update_status("checking_step0_cycle_skip", pml=manifest["pml"])
    initial = pressure(make_operator(model["vp_init"], model["rho"], geom, pulse, cells), "初模").cpu().numpy()
    np.savez(FROZEN / "step0_pressure.npz", train=initial[:ntrain], holdout=initial[ntrain:])
    return complete_preparation(model, geom, pulse, reference, initial, manifest)


def resume_preparation():
    """在报告保存失败后复用已冻结的 64 格参考炮集、PML 结果与初模压力。"""
    prior_status = json.loads((LOGS / "failed_preparation_status.json").read_text(encoding="utf-8"))
    if prior_status["phase"] != "failed" or prior_status["previous_status"]["phase"] != "checking_step0_cycle_skip":
        raise RuntimeError("仅支持从已有初模炮集的报告保存故障恢复")
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    with np.load(FROZEN / manifest["data"]) as arrays:
        model = {key: arrays[key] for key in ("vp_true", "vp_init", "rho", "x_m", "z_m")}
        geom = {key: arrays[key] for key in ("source_x", "source_x_train", "source_x_holdout", "source_z",
                                             "receiver_x", "receiver_z")}
    with np.load(FROZEN / manifest["wavelet"]["file"]) as arrays:
        pulse = arrays["wavelet"]
    with np.load(FROZEN / manifest["reference_file"]) as arrays:
        reference = np.concatenate((arrays["train"], arrays["holdout"]))
    with np.load(FROZEN / "step0_pressure.npz") as arrays:
        initial = np.concatenate((arrays["train"], arrays["holdout"]))
    if (tuple(reference.shape) != tuple(manifest["reference_shape"]) or initial.shape != reference.shape
            or not np.isfinite(reference).all() or not np.isfinite(initial).all()
            or len(pulse) != EFFECTIVE["nt"] or EFFECTIVE["dt_s"] != manifest["time"]["dt_s"]
            or EFFECTIVE["pml_cells"] != manifest["pml"]["selected_cells"]):
        raise ValueError("恢复时冻结炮集、离散参数或 PML 设置不一致")
    update_status("resuming_frozen_step0", previous_pid=prior_status["pid"], pml=manifest["pml"])
    return complete_preparation(model, geom, pulse, reference, initial, manifest)


def complete_preparation(model, geom, pulse, reference, initial, manifest):
    """从冻结初模及参考炮集生成时移报告，并计算独立留出初值。"""
    ntrain = len(geom["source_x_train"])
    offset_m = np.abs(geom["source_x"][:, None] - geom["receiver_x"][None, :]) * CONFIG["model"]["dx_m"]
    dt_s, f_peak = EFFECTIVE["dt_s"], manifest["wavelet"]["f_peak_hz"]
    if os.environ.get("SANDBOX_RESUME_FROZEN") == "1":
        with np.load(FROZEN / "step0_lag.npz") as lag:
            if not np.array_equal(lag["offset_m"], offset_m):
                raise ValueError("冻结时移的炮检几何与参考记录不一致")
            manifest["step0_cycle_skip"] = summarize_cycle_skip(
                lag["lag_s"], lag["envelope_correlation"], lag["search_edge"], offset_m, dt_s, f_peak, ntrain)
    else:
        manifest["step0_cycle_skip"] = cycle_skip(initial, reference, offset_m, dt_s, f_peak, ntrain)
    manifest["step0_cycle_skip"]["lags_file"] = "step0_lag.npz"
    manifest["step0_cycle_skip"]["pressure_file"] = "step0_pressure.npz"
    save_json(FROZEN / "manifest.json", manifest)
    obs = torch.as_tensor(reference, dtype=torch.float32, device=DEVICE)
    initial_holdout = raw_relative_l2(torch.as_tensor(initial[ntrain:], device=DEVICE), obs[ntrain:])
    return model, geom, pulse, obs, initial_holdout, manifest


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
def calibrate_lambda(pulse):
    """用同一滤波子波的 +100 ms 延迟标定混合权重，记录 1D 两项损失。"""
    arm = ARMS[HYBRID]
    dt_s = EFFECTIVE["dt_s"]
    lag_s = arm["calibration_lag_s"]
    t_s = np.arange(len(pulse)) * dt_s
    delayed = np.interp(t_s - lag_s, t_s, pulse, left=0.0, right=0.0).astype(np.float32)
    obs = torch.as_tensor(pulse, device=DEVICE)[None, :, None]
    syn = torch.as_tensor(delayed, device=DEVICE)[None, :, None]
    ws = make_ws(arm["rho"])
    ws_value = float(ws(syn, obs))
    l2_value = float(peak_normalized_l2(syn, obs))
    if not all(math.isfinite(value) and value > 0.0 for value in (ws_value, l2_value)):
        raise FloatingPointError("子波标定要求两项失配为有限正值")
    ratio = arm["calibration_l2_over_ws"]
    weight = ratio * ws_value / l2_value
    np.savez(FROZEN / "hybrid_calibration_wavelets.npz", reference=pulse, delayed=delayed, t_s=t_s)
    return dict(lambda_l2=weight, lag_s=lag_s, lag_samples=lag_s / dt_s, l2=l2_value, ws=ws_value,
                weighted_l2_over_ws=ratio, weighted_l2_fraction=ratio / (1.0 + ratio),
                sinkhorn_max_iterations=ws.last_iterations, sinkhorn_max_residual=ws.last_residual,
                wavelets_file="hybrid_calibration_wavelets.npz",
                shift_method="linear interpolation on the sampled wavelet with zero outside the record")


def objective(operator, obs, ws, arm, batch, segments, sediment, *, backward, components=False):
    """计算全炮失配。梯度按炮子集求和，每个 Adam 步只使用一次全炮梯度。"""
    vp = operator.model.vp
    vp.grad = None
    if components:
        grad_ws = torch.zeros_like(vp)
        grad_l2 = torch.zeros_like(vp)
    total_ws, total_l2 = 0.0, 0.0
    max_iter, max_residual = 0, 0.0
    weight = EFFECTIVE["lambda_l2"] if arm == HYBRID else 1.0
    with torch.set_grad_enabled(backward):
        for first in range(0, len(obs), batch):
            indices = np.arange(first, min(first + batch, len(obs)))
            prediction = operator.forward(shot_index=indices, checkpoint_segments=segments if backward else 0)["p"]
            reference = obs[first:first + len(indices)]
            # 分量诊断先对合成压力求导，随后两次独立反传进入物理模型；梯度取模型同一点。
            data = prediction.detach().requires_grad_(True) if components else prediction
            j_ws = ws(data, reference, shot_index=indices) if ws is not None else None
            j_l2 = peak_normalized_l2(data, reference) if arm in ("l2", HYBRID) else None
            if j_ws is not None:
                total_ws += float(j_ws.detach())
                max_iter = max(max_iter, ws.last_iterations)
                max_residual = max(max_residual, ws.last_residual)
            if j_l2 is not None:
                total_l2 += float(j_l2.detach())
            loss = j_l2 if ws is None else j_ws if j_l2 is None else j_ws + weight * j_l2
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"{arm}: 训练失配出现非有限值")
            if components:
                data_ws = torch.autograd.grad(j_ws, data)[0]
                data_l2 = torch.autograd.grad(weight * j_l2, data)[0]
                prediction.backward(data_ws, retain_graph=True)
                grad_ws.add_(vp.grad)
                vp.grad = None
                prediction.backward(data_l2)
                grad_l2.add_(vp.grad)
                vp.grad = None
            elif backward:
                loss.backward()

    row = dict(loss=total_ws + weight * total_l2,
               loss_ws=total_ws if ws is not None else None, loss_peak_l2=total_l2 if arm in ("l2", HYBRID) else None,
               sinkhorn_max_iterations=max_iter if ws is not None else None,
               sinkhorn_max_residual=max_residual if ws is not None else None)
    if components:
        ws_vector = grad_ws[sediment].double()
        l2_vector = grad_l2[sediment].double()
        ws_norm = float(torch.linalg.vector_norm(ws_vector))
        l2_norm = float(torch.linalg.vector_norm(l2_vector))
        row["hybrid_diagnostics"] = dict(r_J=weight * total_l2 / total_ws if total_ws != 0 else None,
                                         r_g=l2_norm / ws_norm if ws_norm > 0 else None,
                                         cosine=float(torch.nn.functional.cosine_similarity(
                                             ws_vector, l2_vector, dim=0, eps=0.0).clamp(-1, 1))
                                         if ws_norm > 0 and l2_norm > 0 else None,
                                         gradient_norm_ws=ws_norm, gradient_norm_weighted_l2=l2_norm,
                                         weighted_l2=weight * total_l2)
        vp.grad = grad_ws + grad_l2
    if backward:
        vp.grad.masked_fill_(~sediment, 0.0)
        if not bool(torch.isfinite(vp.grad).all()):
            raise FloatingPointError(f"{arm}: 速度梯度出现非有限值")
    return row


def startup_gradients(model, geom, pulse, obs_train, sediment):
    """用各组实际首步梯度确定共同显存配置，成功配置的梯度直接用于正式更新。"""
    failures = []
    for batch, segments in BATCH_OPTIONS:
        states = {}
        try:
            for arm, settings in ARMS.items():
                update_status("first_gradient", arm=arm, model_step=0, batch_size=batch, checkpoint_segments=segments)
                started = perf_counter()
                operator = make_operator(model["vp_init"], model["rho"], geom, pulse, EFFECTIVE["pml_cells"],
                                         trainable=True)
                ws = make_ws(settings["rho"], training=True, ntrain=len(obs_train)) if "rho" in settings else None
                report = objective(operator, obs_train, ws, arm, batch, segments, sediment, backward=True,
                                   components=arm == HYBRID)
                states[arm] = (operator, ws, report, perf_counter() - started)
                print(json.dumps(dict(event="first_gradient_ready", arm=arm, seconds=states[arm][3],
                                      **report), ensure_ascii=False), flush=True)
        except RuntimeError as exc:
            message = str(exc)
            if not (isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in message.lower()):
                raise
            failures.append(dict(arm=arm, batch_size=batch, checkpoint_segments=segments, error=message))
            states.clear()
            operator = ws = None
            update_status("retrying_startup_memory", failures=failures)
        else:
            EFFECTIVE.update(batch_size=batch, checkpoint_segments=segments,
                             microbatches_per_step=math.ceil(len(obs_train) / batch), startup_oom=failures)
            save_json(RUN / "config.json", CONFIG)
            return states
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError(f"全部共同显存配置均不足: {failures}")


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


def run_arm(arm, state, obs_train, obs_holdout, vp_true, sediment, deep, initial_holdout, *, hybrid_steps=None):
    """单组进行 100 次实际网格更新，返回终模及带明确模型步号的指标。"""
    options = CONFIG["optimization"]
    box = tuple(CONFIG["model"]["inversion_clip_m_s"])
    batch, segments = EFFECTIVE["batch_size"], EFFECTIVE["checkpoint_segments"]
    steps, interval = options["steps"], options["diagnostic_interval"]
    operator, ws, first_report, first_seconds = state
    vp = operator.model.vp
    # 仅训练参数参与护栏快照与 Adam；密度不参与状态回滚，且全程固定。
    parameters = torch.nn.ParameterList([vp])
    adam = torch.optim.Adam(parameters, lr=1.0, betas=tuple(options["adam_betas"]), eps=options["adam_epsilon"])
    guard = PhysicalStepGuard(sediment, {"deep": deep}, box, **options["physical_step_guard"])
    start = perf_counter()
    lr_cal = calibrate_learning_rate(vp, adam, guard, box, options["start_rms_m_s"],
                                     options["start_rms_tolerance_m_s"])
    calibration_seconds = perf_counter() - start
    adam.param_groups[0]["lr"] = lr_cal
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=steps, eta_min=options["eta_min_fraction"] * lr_cal)
    EFFECTIVE.setdefault("lr_cal_m_s", {})[arm] = lr_cal
    destination = RESULTS / arm
    if STATUS_PATH == LOGS / "status.json":
        save_json(RUN / "config.json", CONFIG)
    else:
        save_json(destination / "effective.json", EFFECTIVE)
    initial_row = dict(step=0, holdout_raw_relative_l2=initial_holdout, **model_metrics(vp, vp_true, sediment, deep))
    append_history(destination / "history.jsonl", initial_row)
    rows = [initial_row]
    objective_rows, hybrid_rows = [], []
    holdout_indices = np.arange(len(obs_train), len(obs_train) + len(obs_holdout))
    update_status("inverting", arm=arm, completed_steps=0, total_steps=steps, lr_cal=lr_cal,
                  first_objective_seconds=first_seconds)
    for step in range(1, steps + 1):
        started = perf_counter()
        model_step = step - 1
        if step == 1:
            report = first_report
        else:
            report = objective(operator, obs_train, ws, arm, batch, segments, sediment, backward=True,
                               components=arm == HYBRID and (model_step in hybrid_steps if hybrid_steps is not None
                                                              else model_step % interval == 0))
        objective_row = dict(model_step=model_step, **report)
        objective_rows.append(objective_row)
        if "hybrid_diagnostics" in report:
            hybrid_row = dict(step=model_step, **report["hybrid_diagnostics"])
            hybrid_rows.append(hybrid_row)
            append_history(destination / "hybrid_diagnostics.jsonl", hybrid_row)
        previous = vp.detach().clone()
        try:
            _, attempts = guard.step(parameters, adam, scheduler, previous, lambda: project_velocity(vp, box))
        except StepRejected as exc:
            save_json(destination / "rejected_step.json", dict(step=step, attempts=exc.attempts))
            raise
        accepted = attempts[-1]
        if step == 1 and abs(accepted["rms_m_s"] - options["start_rms_m_s"]) > options["start_rms_tolerance_m_s"]:
            raise RuntimeError(f"{arm}: 首次实测速度更新偏离标定目标: {accepted}")
        metric = model_metrics(vp, vp_true, sediment, deep)
        if step % interval == 0 or step == steps:
            metric["holdout_raw_relative_l2"] = raw_relative_l2(
                pressure(operator, f"{arm} 留出炮", holdout_indices), obs_holdout)
        torch.cuda.synchronize()
        seconds = perf_counter() - started + (first_seconds + calibration_seconds if step == 1 else 0.0)
        row = dict(step=step, seconds=seconds, objective_model_step=model_step,
                   loss=report["loss"], loss_ws=report["loss_ws"], loss_peak_l2=report["loss_peak_l2"],
                   sinkhorn_max_iterations=report["sinkhorn_max_iterations"],
                   sinkhorn_max_residual=report["sinkhorn_max_residual"], **metric,
                   step_guard=accepted, step_attempts=attempts, next_nominal_lr=adam.param_groups[0]["lr"])
        rows.append(row)
        append_history(destination / "history.jsonl", row)
        update_status("inverting", arm=arm, completed_steps=step, total_steps=steps, last_step_seconds=seconds,
                      elapsed_step_seconds=sum(item["seconds"] for item in rows[1:]),
                      sediment_rmse_m_s=metric["sediment_rmse_m_s"], deep_rmse_m_s=metric["deep_rmse_m_s"],
                      first_step_rms_m_s=rows[1]["step_guard"]["rms_m_s"])

    # 最后一次目标诊断与终模对应；混合组在 step 100 仍测实际梯度，不进行 Adam 更新。
    update_status("evaluating_final_objective", arm=arm, completed_steps=steps, total_steps=steps)
    start = perf_counter()
    final_report = objective(operator, obs_train, ws, arm, batch, segments, sediment,
                             backward=arm == HYBRID, components=arm == HYBRID)
    torch.cuda.synchronize()
    final_seconds = perf_counter() - start
    objective_rows.append(dict(model_step=steps, **final_report))
    if arm == HYBRID:
        hybrid_row = dict(step=steps, **final_report["hybrid_diagnostics"])
        hybrid_rows.append(hybrid_row)
        append_history(destination / "hybrid_diagnostics.jsonl", hybrid_row)
    final = vp.detach().cpu().numpy()
    np.save(destination / "vp_final.npy", final)
    summary = dict(lr_cal_m_s=lr_cal, eta_min_m_s=options["eta_min_fraction"] * lr_cal,
                   first_step_update_rms_m_s=rows[1]["step_guard"]["rms_m_s"],
                   step_seconds=[row["seconds"] for row in rows[1:]], final_objective_seconds=final_seconds,
                   step0_metrics=initial_row, final_metrics={key: rows[-1][key] for key in metric},
                   final_objective=final_report, history=rows, objective_history=objective_rows,
                   hybrid_diagnostics=hybrid_rows, vp_final_file=str((destination / "vp_final.npy").relative_to(RUN)))
    save_json(destination / "summary.json", summary)
    return final, summary


def plot_results(model, finals, summaries):
    """统一坐标和色标绘制终模、残差、收敛曲线及三条实际网格深度剖面。"""
    import matplotlib.pyplot as plt

    x = model["x_m"] / 1000.0
    z = model["z_m"] / 1000.0
    true, initial = model["vp_true"], model["vp_init"]
    titles = {"l2": "L2", "ws_default": "WS, rho=0.211209", "ws_rho040": "WS, rho=0.040",
              HYBRID: "WS, rho=0.040 + scaled L2"}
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
                                          ("holdout_raw_relative_l2", "Three-shot holdout relative L2"))):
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


def main():
    """依次完成冻结数据、统一资源选择、四组更新及可对照的归档。"""
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != CONFIG["gpu"]["uuid"]
            or os.environ.get("SANDBOX_LAUNCH_PID") != str(os.getpid())):
        raise RuntimeError("必须由本实验 launch.sh 绑定指定 A100 UUID")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("启动进程需要且仅允许看到指定的单张 A100")
    if "A100" not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError("绑定的 CUDA 设备型号不是 A100")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    versioned = (
        "ADFWI/propagator/acoustic_split_pml.py", "ADFWI/propagator/acoustic_propagator.py",
        "ADFWI/model/acoustic_model.py", "ADFWI/fwi/misfit/ws_duot.py", "examples/DR-FWI/workflow/_step_guard.py",
    )
    EFFECTIVE["runtime"] = dict(
        repo_head=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        reused_file_sha256={name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in versioned},
        sandbox_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.version, torch=str(torch.__version__), torch_cuda=torch.version.cuda, scipy=scipy.__version__,
        numpy=np.__version__, physical_gpu_index=CONFIG["gpu"]["physical_index"], gpu_uuid=CONFIG["gpu"]["uuid"],
        gpu_name=torch.cuda.get_device_name(DEVICE), gpu_total_memory_bytes=torch.cuda.get_device_properties(DEVICE).total_memory,
        tf32=False, torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    save_json(RUN / "config.json", CONFIG)
    update_status("preparing", gpu_uuid=CONFIG["gpu"]["uuid"])
    model, geom, pulse, obs, initial_holdout, manifest = prepare()

    update_status("calibrating_hybrid", pml=manifest["pml"], cycle_skip=manifest["step0_cycle_skip"])
    calibration = calibrate_lambda(pulse)
    EFFECTIVE["lambda_l2"] = calibration["lambda_l2"]
    manifest["hybrid_calibration"] = calibration
    save_json(FROZEN / "manifest.json", manifest)
    save_json(RUN / "config.json", CONFIG)
    ntrain = len(geom["source_x_train"])
    obs_train, obs_holdout = obs[:ntrain], obs[ntrain:]
    vp_true = torch.as_tensor(model["vp_true"], device=DEVICE)
    grid_z = torch.as_tensor(model["z_m"], device=DEVICE)[:, None].expand_as(vp_true)
    sediment = grid_z >= CONFIG["model"]["water_rows"] * CONFIG["model"]["dz_m"]
    deep_top, deep_bottom = CONFIG["model"]["deep_bounds_m"]
    deep = (grid_z >= deep_top) & (grid_z <= deep_bottom)
    states = startup_gradients(model, geom, pulse, obs_train, sediment)
    finals, summaries = {}, {}
    for arm in ARMS:
        finals[arm], summaries[arm] = run_arm(arm, states.pop(arm), obs_train, obs_holdout,
                                             vp_true, sediment, deep, initial_holdout)
    update_status("plotting")
    plot_results(model, finals, summaries)
    save_json(RUN / "comparison_summary.json",
              dict(experiment=CONFIG["experiment"], seed=CONFIG["seed"], effective=EFFECTIVE, frozen=manifest,
                   initial_holdout_raw_relative_l2=initial_holdout, arms=summaries,
                   figures=["velocity_comparison.png", "residual_comparison.png", "curves_and_profiles.png"],
                   definitions=dict(objective="训练损失在对应 Adam 更新前计算，终模另有目标诊断",
                                    holdout="三个留出炮所有原始压力样点的 L2 范数比，未做观测峰值归一化",
                                    timing="各步含目标、梯度、物理护栏及该步要求的留出；首步也含首步标定",
                                    parameterization="沉积层原始逐网格 Vp，固定水层，无外加梯度变换")))
    update_status("completed", summary="comparison_summary.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        previous = LOGS / "status.json"
        failed_phase = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else None
        update_status("failed", error=str(exc), previous_status=failed_phase)
        sys.exit(1)
