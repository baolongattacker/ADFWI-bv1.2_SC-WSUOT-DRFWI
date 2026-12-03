"""3.2 km 长孔径 SC-WSUOT 试验，数据、QC 和两阶段成果均单独归档。"""

import argparse
import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, correlate, sosfilt

import run_sc_wsuot_imaging as imaging
from run_sc_wsuot_ablation import LateWeightedL2, ScaledFWI, ScaledGrid, ScaledTV, parameter_scale

small = imaging.small
ROOT = imaging.DATA_ROOT / "sc_wsuot_wide"
NX, NZ = 256, 64
STAGE1_CASES = imaging.HD_CASES[:4]
WS_CONFIG = dict(small.WS_CONFIG, time_bin=18)
STAGE2_SCHEDULE = ((12, 40), (18, 50), (28, 60))
CHECKPOINT_SEGMENTS = 24


def predict(vp, data, cfg, wavelet, device):
    """输入 Vp（m/s）和因果子波，输出 [炮, 时间, 检波器] 压力。"""
    survey = imaging.make_survey(data, cfg, wavelet)
    return imaging.forward_pressure(vp, data["rho"], survey, cfg, device)


def load_data(root):
    """校验长孔径数据指纹，返回炮集、模型数组和正演配置。"""
    cfg = json.loads((root / "config.json").read_text())
    path = root / "data.npz"
    if small.sha256(path) != cfg["data_sha256"]:
        raise RuntimeError("长孔径炮集指纹与配置不符")
    with np.load(path) as archive:
        return dict(archive), cfg


def prepare(root, device):
    """生成同一 Vp（m/s）下的三组频段炮集及全宽观测几何。"""
    if (root / "config.json").exists():
        load_data(root)
        return
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(nx=NX, nz=NZ, nt=1467, dt_s=.0015, dx_m=12.5, dz_m=12.5,
               nabc=40, source_f0_hz=15., source_delay_s=small.SOURCE_DELAY,
               minimum_stage1_offset_m=600., interface_rows=[14, 34, 52],
               center_x_m=[800., 2400.], anomaly_center_x_m=1800.)
    iz, ix = np.mgrid[:NZ, :NX]
    true_vp = np.select([iz < 14, iz < 34, iz < 52], [1950., 2450., 2900.], default=3250.)
    anomaly = ((iz - 24) / 7) ** 2 + ((ix - 144) / 10) ** 2 <= 1
    true_vp[anomaly] += 350.
    data = dict(vp_true=true_vp.astype(np.float32), anomaly=anomaly,
                vp_init=(1350. + 1000. * iz / (NZ - 1)).astype(np.float32),
                rho=np.full((NZ, NX), 2000., dtype=np.float32),
                source_x=np.arange(4, NX, 8), receiver_x=np.arange(0, NX, 2))
    offsets = np.abs(data["source_x"][:, None] - data["receiver_x"][None, :]) * cfg["dx_m"]
    data["offset_m"] = offsets
    data["stage1_mask"] = offsets >= cfg["minimum_stage1_offset_m"]
    dt, nt = cfg["dt_s"], cfg["nt"]
    data["t"], raw_wavelet = small.wavelet(nt, dt, cfg["source_f0_hz"], t0=cfg["source_delay_s"])
    raw = predict(data["vp_true"], data, cfg, raw_wavelet, device)
    cfg["bands"] = {}
    for high, _ in STAGE2_SCHEDULE:
        # 压力和震源使用同一因果算子，回放校验时间和相位口径。
        sos = butter(4, [6., high], fs=1 / dt, btype="bandpass", output="sos")
        wavelet = sosfilt(sos, raw_wavelet)
        pressure = sosfilt(sos, raw, axis=1).astype(np.float32)
        replay = predict(data["vp_true"], data, cfg, wavelet, device)
        error = small.rms(replay - pressure) / small.rms(pressure)
        if error >= 1.e-4:
            raise RuntimeError(f"6–{high} Hz 正演回放误差 {error:.3g}")
        power = np.abs(np.fft.rfft(wavelet, 4096)) ** 2
        frequency = np.fft.rfftfreq(4096, dt)
        f99 = float(frequency[np.searchsorted(np.cumsum(power), .99 * power.sum())])
        cfg["bands"][str(high)] = dict(replay_relative_error=error, f99_hz=f99,
                                        source_peak_hz=float(frequency[power.argmax()]),
                                        min_points_per_wavelength=small.VP_BOUND[0] / (f99 * cfg["dx_m"]))
        data[f"p_{high}"], data[f"wavelet_{high}"] = pressure, wavelet
        print(f"6–{high} Hz 回放相对误差 {error:.3g}", flush=True)
    gain = 1. / small.rms(data["p_28"])
    for high, _ in STAGE2_SCHEDULE:
        data[f"p_{high}"] *= gain
        data[f"wavelet_{high}"] *= gain
    uniform = np.full_like(data["vp_true"], small.VP_BOUND[1])
    bound = predict(uniform, data, cfg, data["wavelet_28"], device)
    early_rms = small.rms(bound[:, :nt//2])
    late_rms = small.rms(bound[:, -100:])
    if early_rms <= 0. or late_rms >= early_rms:
        raise RuntimeError("最高速度均匀模型的晚时压力未衰减")
    data["p_init_12"] = predict(data["vp_init"], data, cfg, data["wavelet_12"], device)
    cfg.update(gain=gain, shots=len(data["source_x"]), receivers=len(data["receiver_x"]),
               stage1_traces=int(data["stage1_mask"].sum()), max_offset_m=float(offsets.max()),
               last_sample_s=(nt-1)*dt,
               pml_qc=dict(uniform_vp_m_s=small.VP_BOUND[1], early_rms=early_rms, late_rms=late_rms,
                           tail_ratio=late_rms/early_rms, cfl_axial=small.VP_BOUND[1]*dt/cfg["dx_m"]))
    small.save_npz(root / "data.npz", **data)
    cfg["data_sha256"] = small.sha256(root / "data.npz")
    small.save_json(root / "config.json", cfg)
    print(f"长孔径炮集已生成，{cfg['stage1_traces']} 条长偏移道。", flush=True)


def headwave_geometry(offsets, cfg):
    """输入偏移距 m，返回层状近似首波时刻 s、基底临界与超车距 m。"""
    velocity = np.array([1950., 2450., 2900., 3250.])
    thickness = np.array([175. - 2 * cfg["dz_m"], 250., 225.])
    arrivals = [offsets / velocity[0]]
    intercepts = [0.]
    critical = []
    for i in range(1, len(velocity)):
        sine = velocity[:i] / velocity[i]
        cosine = np.sqrt(1. - sine ** 2)
        intercept = 2. * np.sum(thickness[:i] * cosine / velocity[:i])
        minimum_offset = 2. * np.sum(thickness[:i] * sine / cosine)
        intercepts.append(intercept)
        critical.append(minimum_offset)
        arrivals.append(np.where(offsets >= minimum_offset, intercept + offsets / velocity[i], np.inf))
    crossover = (intercepts[3] - intercepts[2]) / (1. / velocity[2] - 1. / velocity[3])
    return np.min(arrivals, axis=0), float(critical[-1]), float(crossover)


def arrival_qc(p_obs, p_syn, data, cfg):
    """在理论首波附近匹配低频波包，返回长偏移及基底首波道的毫秒偏移。"""
    offsets = data["offset_m"]
    arrivals, critical, crossover = headwave_geometry(offsets, cfg)
    dt = cfg["dt_s"]
    source_peak = data["t"][np.argmax(np.abs(data["wavelet_12"]))]
    half_cycle = .5 / cfg["bands"]["12"]["source_peak_hz"]
    lags_ms = np.full(offsets.shape, np.nan)
    scores = np.full(offsets.shape, np.nan)
    for shot, receiver in np.argwhere(data["stage1_mask"]):
        center = round((arrivals[shot, receiver] + source_peak) / dt)
        start, stop = center - round(.060 / dt), center + round(.085 / dt) + 1
        lo, hi = max(0, start - round(.100 / dt)), min(cfg["nt"], stop + round(.900 / dt))
        if start < 0 or stop > cfg["nt"] or hi - lo < stop - start:
            continue
        ref = p_obs[shot, start:stop, receiver].astype(np.float64)
        syn = p_syn[shot, lo:hi, receiver].astype(np.float64)
        norm = np.linalg.norm(ref) * np.sqrt(np.convolve(syn ** 2, np.ones(len(ref)), mode="valid"))
        corr = correlate(syn, ref, mode="valid") / np.maximum(norm, 1.e-30)
        # 跳周体检需要可匹配的记录；丢失的波包计入未解，避免以零时差填补。
        corr[norm < 1.e-8 * max(float(norm.max()), 1.e-30)] = -1.
        best = int(corr.argmax())
        scores[shot, receiver] = corr[best]
        if corr[best] >= .55:
            lags_ms[shot, receiver] = (lo + best - start) * 1000. * dt
    summary = dict(half_cycle_ms=1000.*half_cycle, critical_offset_m=critical, crossover_offset_m=crossover)
    for label, mask in (("stage1", data["stage1_mask"]), ("basement_first_arrival", offsets >= crossover)):
        valid = mask & np.isfinite(lags_ms)
        lag = lags_ms[valid]
        count = int(mask.sum())
        unresolved = count - len(lag) + int((np.abs(lag) >= 1000.*half_cycle).sum())
        summary[label] = dict(traces=count, matched_traces=int(valid.sum()),
                              unresolved_fraction=unresolved/count if count else None,
                              median_lag_ms=float(np.median(lag)) if len(lag) else None,
                              median_abs_lag_ms=float(np.median(np.abs(lag))) if len(lag) else None)
    return summary, lags_ms, scores


def make_network(shape, device):
    """固定隐变量和随机初权，输出严格零起步的 m/s 速度增量。"""
    torch.manual_seed(small.SEED)
    backbone = imaging.CNN(shape, in_channels=[64, 64, 32], unit=1000, device=device).to(device)
    return small.ZeroInitDeltaNet(backbone)


def first_step_qc(data, cfg, device):
    """同一 WS-dUOT 梯度测试多组首个 Adam 更新，返回共用 CNN 步长。"""
    start = data["vp_init"]
    net = make_network(start.shape, device)
    survey = imaging.make_survey(data, cfg, data["wavelet_12"])
    model = imaging.make_model(start, data["rho"], cfg, device, network=net)
    prop = imaging.make_propagator(model, survey, device)
    mask = torch.as_tensor(data["stage1_mask"], device=device)
    obs = torch.as_tensor(data["p_12"], device=device) * mask[:, None, :]
    loss = imaging.Misfit_WS_dUOT(cfg["dt_s"], **WS_CONFIG, trace_mask=mask)
    pressure = prop.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)["p"] * mask[:, None, :]
    loss.forward(pressure, obs).backward()
    params = list(net.parameters())
    initial = [param.detach().clone() for param in params]
    trials = []
    rates = [1.e-4]
    for _ in range(4):
        rate = rates[-1]
        torch.optim.Adam(params, lr=rate).step()
        with torch.no_grad():
            model.forward()
            update = model.get_model("vp") - start
            rms = small.rms(update[4:60, 8:-8])
            for param, saved in zip(params, initial):
                param.copy_(saved)
        trials.append(dict(lr=rate, interior_rms_m_s=rms))
        if 8. <= rms <= 12.:
            return dict(lr=rate, trials=trials, loss="WS-dUOT")
        if rms <= 0.:
            break
        rates.append(rate * 10. / rms)
    raise RuntimeError(f"CNN 首步 RMS 未落在 8–12 m/s：{trials}")


def fast_qc(root, device):
    """测量基底差分信号时间窗及 L2、TV、ScaledGrid 的中心差分误差。"""
    data, cfg = load_data(root)
    out = root / "fast_qc"
    out.mkdir(exist_ok=True)
    if (out / "summary.json").is_file():
        return
    dt = cfg["dt_s"]
    wavelet = data["wavelet_28"]
    obs = torch.as_tensor(data["p_28"], device=device)
    truth = data["vp_true"]
    no_base = truth.copy()
    no_base[52:] = no_base[51]
    no_base_pressure = predict(no_base, data, cfg, wavelet, device)
    delta = data["p_28"] - no_base_pressure
    energy = np.square(delta, dtype=np.float64).sum(axis=(0, 2))
    ratio = float(energy.sum() / np.square(data["p_28"], dtype=np.float64).sum())
    if ratio <= 0.:
        raise RuntimeError("有/无基底的压力差分为零")
    lo, hi = np.searchsorted(np.cumsum(energy), np.array([.05, .95]) * energy.sum()) * dt
    if lo >= hi:
        raise RuntimeError("基底信号的 5%–95% 时间窗退化")
    center, sigma = float((lo + hi)/2), float((hi - lo)/2)
    gain = (1. + 5.*np.exp(-.5*((data["t"]-center)/sigma)**2)).astype(np.float32)
    theory, critical, crossover = headwave_geometry(data["offset_m"], cfg)
    far = data["offset_m"] >= crossover
    if not np.any(far):
        raise RuntimeError("没有超过基底首波超车距的观测道")
    pulse_peak = data["t"][np.argmax(np.abs(wavelet))]
    near_onset = np.abs(data["t"][None, :, None] - (theory[:, None, :] + pulse_peak)) <= .06
    near_onset &= far[:, None, :]
    onset_delta = delta[near_onset]
    onset_total = data["p_28"][near_onset]
    longest = np.unravel_index(data["offset_m"].argmax(), theory.shape)
    basement = dict(energy_ratio=ratio, amplitude_ratio=float(np.sqrt(ratio)),
                    energy_5_95_time_s=[float(lo), float(hi)], center_s=center, sigma_s=sigma,
                    gain_max=float(gain.max()), tail_5pct_energy_ratio=float(energy[int(.95*cfg["nt"]):].sum()/energy.sum()),
                    critical_offset_m=critical, crossover_offset_m=crossover,
                    traces_over_critical=int((data["offset_m"] >= critical).sum()), traces_over_crossover=int(far.sum()),
                    max_offset_theoretical_first_arrival_s=float(theory[longest]),
                    onset_window_far_relative_pressure=small.rms(onset_delta)/small.rms(onset_total))
    initial_arrivals, lags, scores = arrival_qc(data["p_12"], data["p_init_12"], data, cfg)
    print(f"基底窗 {lo:.4f}–{hi:.4f} s，超车距外 {far.sum()} 道；开始梯度体检。", flush=True)

    start = data["vp_init"]
    scale = parameter_scale(cfg)
    survey = imaging.make_survey(data, cfg, wavelet)
    model = ScaledGrid(start, data["rho"], cfg, scale, device)
    prop = imaging.make_propagator(model, survey, device)
    l2 = imaging.Misfit_waveform_L2(dt=dt)
    syn = prop.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)["p"]
    l2.forward(syn, obs).backward()
    grad_vp = model.vp.grad.detach().cpu().numpy()
    grad_u = model.u.grad.detach().cpu().numpy()
    tv = ScaledTV(1.)
    tv.alphaz = .25
    # 线性初模的内域二阶差分近零，使用含真实阶跃的 Vp 校验非零 TV 导数。
    vp_tv = torch.tensor(truth, dtype=torch.float64, requires_grad=True)
    tv(vp_tv).backward()
    grad_tv = vp_tv.grad.numpy()

    finite_diff = {}
    for name, grad in (("l2", grad_vp), ("smooth_tv", grad_tv), ("scaled_grid", grad_u)):
        direction = np.zeros_like(grad)
        direction[45:58, 8:-8] = grad[45:58, 8:-8]
        direction /= max(float(np.abs(direction).max()), 1.e-20)
        physical_direction = direction * scale if name == "scaled_grid" else direction
        autodiff = float(np.sum(grad * direction, dtype=np.float64))
        values = []
        for step in (-.5, .5):
            if name == "smooth_tv":
                vp = vp_tv.detach() + step * torch.as_tensor(direction)
                values.append(float(tv(vp)))
            else:
                vp = start + step * physical_direction
                pressure = torch.as_tensor(predict(vp, data, cfg, wavelet, device), device=device)
                values.append(float(l2.forward(pressure, obs)))
        numerical = values[1] - values[0]
        relative_error = abs(numerical - autodiff) / max(abs(autodiff), 1.e-20)
        finite_diff[name] = dict(autodiff=autodiff, finite_difference=numerical, relative_error=relative_error)
    small.save_npz(out / "diagnostics.npz", basement_time_energy=energy, late_time_gain=gain, initial_lags_ms=lags,
                   initial_xcorr=scores, data_gradient=grad_vp, scaled_gradient=grad_u, tv_gradient=grad_tv)
    small.save_json(out / "gradient_qc.json", finite_diff)
    print(f"中心差分 {finite_diff}", flush=True)
    if any(item["relative_error"] >= .05 for item in finite_diff.values()):
        raise RuntimeError("中心差分梯度相对误差超过 5%")
    del prop, model, syn
    calibration = first_step_qc(data, cfg, device)
    small.save_json(out / "summary.json", dict(data_sha256=cfg["data_sha256"], basement=basement,
                                               finite_difference=finite_diff, initial_arrivals=initial_arrivals,
                                               cnn_calibration=calibration))
    print(f"CNN 首步标定 {calibration}", flush=True)


def model_metrics(vp, data, cfg):
    """返回全宽及中心区 Vp 偏差、界面跳幅（m/s）和基底脊深（m）。"""
    truth = data["vp_true"]
    anomaly = data["anomaly"]
    x_m = np.arange(cfg["nx"]) * cfg["dx_m"]
    z_m = np.arange(cfg["nz"]) * cfg["dz_m"]
    center_lo, center_hi = cfg["center_x_m"]
    results = {}
    for name, cols in (("full", np.ones(cfg["nx"], dtype=bool)),
                       ("center", (x_m >= center_lo) & (x_m < center_hi))):
        err = vp[:, cols] - truth[:, cols]
        excluded = anomaly[:, cols]
        profile = np.median(vp[:, cols], axis=1)
        jumps = np.diff(profile, prepend=profile[0])
        ridge_row = int(np.argmax(jumps[47:55])) + 47
        host = vp[14:34, cols][~excluded[14:34]]
        anomaly_mean = float(vp[:, cols][excluded].mean())
        metrics = dict(full_depth_rmse_m_s=small.rms(err),
                       anomaly_contrast_m_s=anomaly_mean - float(host.mean()),
                       interface_jump_m_s={str(int(z_m[row])): float(jumps[row]) for row in cfg["interface_rows"]},
                       basement_ridge_depth_m=float(z_m[ridge_row]),
                       basement_ridge_positive_jump_m_s=float(max(0., jumps[ridge_row])),
                       basement_ridge_amp_m_s=float(profile[48:55].max() - profile[46:51].min()))
        for start, stop in ((50, 425), (425, 500), (500, 650), (425, 650), (650, 750), (650, 800)):
            rows = (z_m >= start) & (z_m < stop)
            error = err[rows][~excluded[rows]]
            metrics[f"rmse_{start}_{stop}_m_s"] = small.rms(error)
            metrics[f"mean_bias_{start}_{stop}_m_s"] = float(error.mean())
        results[name] = metrics
    return results


def validate_recipe(path, recipe):
    """记录可复现参数；同一输出目录仅允许同一数值配方继续运行。"""
    recipe = json.loads(json.dumps(recipe))
    if path.exists() and json.loads(path.read_text()) != recipe:
        raise RuntimeError(f"已有配方与本次参数不一致：{path}")
    small.save_json(path, recipe)


def iterate(fwi, optimizer, scheduler, output, updates, offset, device):
    """按全炮迭代，保存速度、损失、原生优化器状态及全局更新编号。"""
    checkpoint = output / "checkpoint.pt"
    models, losses, times = [], [], []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        models, losses, times = state["models"], state["losses"], state["block_seconds"]
        fwi.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        fwi.model.forward()
        del state
    completed = len(models)
    if completed > updates or completed != len(losses):
        raise RuntimeError(f"检查点与预算不符：{checkpoint}")
    for start in range(completed, updates, 5):
        stop = min(start + 5, updates)
        begin = time.perf_counter()
        for step in range(start, stop):
            fwi.forward(iteration=1, start_iter=offset + step, batch_size=fwi.propagator.src_n,
                        checkpoint_segments=CHECKPOINT_SEGMENTS)
            models.append(fwi.iter_vp[-1].copy())
            losses.append(float(fwi.iter_loss[-1]))
            if not np.isfinite(losses[-1]) or not np.isfinite(models[-1]).all():
                raise RuntimeError(f"{output.name} 更新 {offset+step+1} 出现非有限值")
            # 快照已归档到本地列表，原生 FWI 缓存仅保留当前批次。
            for field in ("iter_vp", "iter_rho", "iter_loss", "cache_iter_index", "iter_vp_grad"):
                if hasattr(fwi, field):
                    getattr(fwi, field).clear()
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - begin)
        temporary = output / "checkpoint.pt.tmp"
        torch.save(dict(model=fwi.model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), models=models, losses=losses,
                        block_seconds=times), temporary)
        temporary.replace(checkpoint)
        small.save_npz(output / "history.npz", update=np.arange(1, stop+1) + offset,
                       vp_m_s=np.asarray(models), loss_before_update=np.asarray(losses),
                       block_seconds=np.asarray(times))
        print(f"{output.name} {stop}/{updates}，loss={losses[-1]:.6g}，{times[-1]/(stop-start):.2f} s/it", flush=True)
    if completed == updates:
        # 如果退出发生在检查点发布后，重建可能尚未写完的科研数组。
        small.save_npz(output / "history.npz", update=np.arange(1, updates+1) + offset,
                       vp_m_s=np.asarray(models), loss_before_update=np.asarray(losses),
                       block_seconds=np.asarray(times))
    return models[-1], losses, sum(times)


def run_stage1(root, case, device):
    """在同一个低频长偏移数据集上完成一组 100 轮 Stage 1 消融。"""
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    if qc["data_sha256"] != cfg["data_sha256"]:
        raise RuntimeError("体检与当前数据指纹不符")
    out = root / "stage1" / case
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        return
    network = make_network(data["vp_init"].shape, device) if case.startswith("dip_") else None
    rate = qc["cnn_calibration"]["lr"] if network is not None else 10.
    ws = case.endswith("ws_duot")
    validate_recipe(out / "recipe.json", dict(case=case, seed=small.SEED, updates=100, lr=rate,
                    checkpoint_segments=CHECKPOINT_SEGMENTS, ws_duot=WS_CONFIG if ws else None,
                    data_sha256=cfg["data_sha256"], scheduler="StepLR(50, .75)"))
    wavelet = data["wavelet_12"]
    survey = imaging.make_survey(data, cfg, wavelet)
    model = imaging.make_model(data["vp_init"], data["rho"], cfg, device, network=network, trainable=True)
    np.testing.assert_array_equal(model.get_model("vp"), data["vp_init"])
    observation = imaging.SeismicData(survey)
    observation.data = {"p": data["p_12"]}
    mask = data["stage1_mask"]
    observation.data_masks = mask[:, None, :]
    loss = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
    if ws:
        loss = imaging.Misfit_WS_dUOT(cfg["dt_s"], **WS_CONFIG, cache_observed=True,
                                     trace_mask=torch.as_tensor(mask, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.75)
    fwi_cls = imaging.AcousticFWI if network is None else imaging.DIP_AcousticFWI
    fwi = fwi_cls(propagator=imaging.make_propagator(model, survey, device), model=model,
                  optimizer=optimizer, scheduler=scheduler, loss_fn=loss, obs_data=observation,
                  gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=False),
                  waveform_normalize=False, cache_result=True, cache_result_epoch=1)
    vp, losses, seconds = iterate(fwi, optimizer, scheduler, out, 100, 0, device)
    del fwi, optimizer, scheduler, model, loss
    pressure = predict(vp, data, cfg, wavelet, device)
    residual = (pressure-data["p_12"]).transpose(0, 2, 1)[mask]
    arrivals, lags, scores = arrival_qc(data["p_12"], pressure, data, cfg)
    metrics = model_metrics(vp, data, cfg)
    metrics.update(pressure_relative_rms=small.rms(residual) / small.rms(data["p_12"].transpose(0,2,1)[mask]),
                   arrivals=arrivals, updates=len(losses), wall_seconds=seconds,
                   native_loss_increases=int((np.diff(losses) > 0).sum()), device=device)
    small.save_npz(out / "final.npz", vp=vp, p_syn=pressure, lags_ms=lags, xcorr=scores)
    small.save_json(out / "metrics.json", metrics)


def run_stage2(root, device):
    """用实测晚时窗、能量缩放 TV 与深度参数缩放接续 Stage 1 终模。"""
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    if qc["data_sha256"] != cfg["data_sha256"]:
        raise RuntimeError("体检与当前数据指纹不符")
    stage1 = root / "stage1" / "dip_ws_duot"
    if not (stage1 / "metrics.json").exists():
        raise RuntimeError("Stage 2 需要完整的 CNN + WS-dUOT Stage 1")
    with np.load(stage1 / "final.npz") as archive:
        vp = archive["vp"]
    out = root / "stage2"
    out.mkdir(exist_ok=True)
    if (out / "metrics.json").exists():
        return
    band_scales = {str(high): (small.rms(data[f"p_{high}"])/small.rms(data["p_28"]))**2
                   for high, _ in STAGE2_SCHEDULE}
    basement = qc["basement"]
    with np.load(root / "fast_qc" / "diagnostics.npz") as archive:
        gain = torch.as_tensor(archive["late_time_gain"], device=device)
    scale = parameter_scale(cfg)
    validate_recipe(out / "recipe.json", dict(schedule=STAGE2_SCHEDULE, band_tv_scales=band_scales,
                    tv_alpha_x=1., tv_alpha_z=.25, tv_base_weight=imaging.TV_WEIGHT,
                    initial_vp_sha256=hashlib.sha256(vp.tobytes()).hexdigest(),
                    data_sha256=cfg["data_sha256"], depth_scale=scale.ravel().tolist(),
                    late_gain_center_s=basement["center_s"], late_gain_sigma_s=basement["sigma_s"],
                    late_gain_max=basement["gain_max"], lr_start=8., lr_end=4., forward_illumination=True,
                    checkpoint_segments=CHECKPOINT_SEGMENTS, scheduler="global cosine, fresh Adam per band"))
    initial = model_metrics(vp, data, cfg)
    initial_fit_path = out / "initial_pressure_fit.json"
    if initial_fit_path.exists():
        initial_fit = json.loads(initial_fit_path.read_text())
    else:
        initial_pressure = predict(vp, data, cfg, data["wavelet_28"], device)
        initial_fit = broadband_fit(initial_pressure, data, basement)
        small.save_json(initial_fit_path, initial_fit)
    total = 0
    budget = sum(updates for _, updates in STAGE2_SCHEDULE)
    seconds = 0.
    for high, updates in STAGE2_SCHEDULE:
        # 各频段保留物理 Vp，重新定中心并清空 Adam 动量。全程共用同一余弦步长轨迹。
        band = out / f"band_{high}"
        band.mkdir(exist_ok=True)
        obs = data[f"p_{high}"]
        survey = imaging.make_survey(data, cfg, data[f"wavelet_{high}"])
        model = ScaledGrid(vp, data["rho"], cfg, scale, device)
        observation = imaging.SeismicData(survey)
        observation.data = {"p": obs}
        optimizer = torch.optim.Adam(model.parameters(), lr=8.)
        optimizer.register_step_post_hook(model.after_update)

        def lr_multiplier(step, offset=total):
            return (6. + 2. * math.cos(math.pi * (offset + step) / budget))/8.

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
        loss = LateWeightedL2(cfg["dt_s"], gain)
        fwi = ScaledFWI(propagator=imaging.make_propagator(model, survey, device), model=model,
                        optimizer=optimizer, scheduler=scheduler, loss_fn=loss, obs_data=observation,
                        gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=True),
                        regularization_fn=ScaledTV(band_scales[str(high)]),
                        regularization_weights_x=[1., 0.], regularization_weights_z=[.25, 0.],
                        waveform_normalize=False, cache_result=True, cache_result_epoch=1)
        vp, losses, elapsed = iterate(fwi, optimizer, scheduler, band, updates, total, device)
        total += len(losses)
        seconds += elapsed
        small.save_json(band / "metrics.json", model_metrics(vp, data, cfg))
        del fwi, model, scheduler, optimizer
    pressure = predict(vp, data, cfg, data["wavelet_28"], device)
    metrics = model_metrics(vp, data, cfg)
    metrics.update(initial=initial, initial_pressure_fit=initial_fit, updates=total,
                   wall_seconds=seconds, device=device, **broadband_fit(pressure, data, basement))
    small.save_npz(out / "final.npz", vp=vp, p_syn=pressure)
    small.save_json(out / "metrics.json", metrics)


def broadband_fit(pressure, data, basement):
    """在同一全频炮集上返回全道和基底时窗远道的无量纲压力残差。"""
    obs = data["p_28"]
    error = pressure - obs
    result = dict(pressure_relative_rms=small.rms(error)/small.rms(obs))
    lo, hi = basement["energy_5_95_time_s"]
    time = (data["t"] >= lo) & (data["t"] <= hi)
    far = data["offset_m"] >= basement["crossover_offset_m"]
    if far.any() and time.any():
        window_obs = obs[:, time, :].transpose(0, 2, 1)[far]
        window_error = error[:, time, :].transpose(0, 2, 1)[far]
        result["basement_window_far_pressure_relative_rms"] = small.rms(window_error)/small.rms(window_obs)
    return result


def report(root):
    """汇总分组结果，绘制全宽速度与残差剖面及中心深度中位速度。"""
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    paths = [root / "stage1" / name for name in STAGE1_CASES] + [root / "stage2"]
    truth = data["vp_true"]
    initial = model_metrics(data["vp_init"], data, cfg)
    cmp_m = .5 * cfg["dx_m"] * (data["source_x"][:, None] + data["receiver_x"][None, :])
    lo, hi = cfg["center_x_m"]
    inside = (cmp_m >= lo) & (cmp_m < hi)
    far = data["offset_m"] >= qc["basement"]["crossover_offset_m"]
    cmp_beyond_crossover = cmp_m[far]
    crossover_span = None
    if cmp_beyond_crossover.size:
        crossover_span = [float(cmp_beyond_crossover.min()), float(cmp_beyond_crossover.max())]
    geometry = dict(center_cmp_traces=int(inside.sum()), center_long_offset_cmp_traces=int((inside & data["stage1_mask"]).sum()),
                    cmp_span_over_crossover_m=crossover_span)
    summary = dict(config=cfg, fast_qc=qc, geometry=geometry, truth=model_metrics(truth, data, cfg), initial=initial, runs={})
    cases = [("True Vp", truth), ("Initial", data["vp_init"])]
    for path in paths:
        if not (path / "metrics.json").is_file():
            continue
        with np.load(path / "final.npz") as archive:
            cases.append((path.name, archive["vp"]))
        summary["runs"][path.name] = json.loads((path / "metrics.json").read_text())
    small.save_json(root / "summary.json", summary)
    lines = ["Velocity metrics in m/s. Depths in m.", "",
             "| Run | Region | RMSE 50–425 | Bias 500–650 | Bias 650–750 | Ridge depth | Jump at 650 | Anomaly contrast |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in [("Initial", initial)] + list(summary["runs"].items()):
        for region in ("full", "center"):
            m = result[region]
            lines.append(f"| {name} | {region} | {m['rmse_50_425_m_s']:.1f} | {m['mean_bias_500_650_m_s']:.1f} | "
                         f"{m['mean_bias_650_750_m_s']:.1f} | {m['basement_ridge_depth_m']:.1f} | "
                         f"{m['interface_jump_m_s']['650']:.1f} | {m['anomaly_contrast_m_s']:.1f} |")
    lines.extend(["", "Stage 1 first-arrival wave packet QC", "",
                  "| Run | Long-offset unresolved | Beyond crossover unresolved | Long-offset median absolute lag (ms) |",
                  "|---|---:|---:|---:|"])
    arrivals = [("Initial", qc["initial_arrivals"])]
    arrivals.extend((name, summary["runs"][name]["arrivals"]) for name in STAGE1_CASES if name in summary["runs"])
    for name, shift in arrivals:
        long = shift["stage1"]
        far = shift["basement_first_arrival"]
        lines.append(f"| {name} | {long['unresolved_fraction']:.2%} | {far['unresolved_fraction']:.2%} | "
                     f"{long['median_abs_lag_ms']:.1f} |")
    (root / "metrics_table.md").write_text("\n".join(lines) + "\n")
    plt = small.plt
    fig, axes = plt.subplots(2, len(cases), figsize=(3.*len(cases), 5.), layout="constrained")
    dx, dz = cfg["dx_m"], cfg["dz_m"]
    extent = (-dx/2, (cfg["nx"]-.5)*dx, (cfg["nz"]-.5)*dz, -dz/2)
    for i, (label, vp) in enumerate(cases):
        model_image = axes[0, i].imshow(vp, extent=extent, vmin=1300., vmax=3300., cmap="viridis", aspect="auto")
        error_image = axes[1, i].imshow(vp-truth, extent=extent, vmin=-1100., vmax=1100.,
                                         cmap="RdBu_r", aspect="auto")
        axes[0, i].set_title(label)
        for axis in axes[:, i]:
            for x_m in cfg["center_x_m"]:
                axis.axvline(x_m, color="black", linestyle=":", linewidth=.5)
        axes[1, i].set_xlabel("Distance (m)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Depth (m)")
    fig.colorbar(model_image, ax=axes[0].tolist(), label="Vp (m/s)")
    fig.colorbar(error_image, ax=axes[1].tolist(), label="Vp residual (m/s)")
    fig.savefig(root / "velocity_comparison.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7., 7.), layout="constrained")
    x = np.arange(cfg["nx"]) * cfg["dx_m"]
    center = (x >= lo) & (x < hi)
    z = np.arange(cfg["nz"]) * cfg["dz_m"]
    for name, vp in cases:
        axis.plot(np.median(vp[:, center], axis=1), z, label=name)
    axis.invert_yaxis()
    axis.set(xlabel="Center median Vp (m/s)", ylabel="Depth (m)")
    axis.legend()
    fig.savefig(root / "center_profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11., 4.), layout="constrained")
    deep = (z >= 425.) & (z < 650.)
    basement = (z >= 650.) & (z < 750.)
    for path in paths:
        bands = [path] if path.name != "stage2" else [path / f"band_{high}" for high, _ in STAGE2_SCHEDULE]
        histories = [band / "history.npz" for band in bands]
        if not all(history.exists() for history in histories):
            continue
        bias_deep, bias_basement, updates = [], [], []
        for history in histories:
            with np.load(history) as archive:
                error = archive["vp_m_s"][:, :, center] - truth[:, center]
                updates.extend(archive["update"])
            bias_deep.extend(error[:, deep].mean(axis=(1, 2)))
            bias_basement.extend(error[:, basement].mean(axis=(1, 2)))
        axes[0].plot(updates, bias_deep, label=path.name)
        axes[1].plot(updates, bias_basement, label=path.name)
    for axis, label in zip(axes, ("425–650 m", "650–750 m")):
        axis.axhline(0., c="black", lw=.5)
        axis.set(xlabel="Update within stage", ylabel="Center mean Vp bias (m/s)", title=label)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels)
    fig.savefig(root / "deep_history.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fast-qc", "stage1", "stage2", "report"))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", choices=STAGE1_CASES)
    args = parser.parse_args()
    root = args.out.resolve()
    data_root = imaging.DATA_ROOT.resolve()
    if root == data_root or (data_root in root.parents and root.relative_to(data_root).parts[0] != ROOT.name):
        parser.error("长孔径输出应与既有实验分离")
    if args.stage == "prepare":
        prepare(root, args.device)
    elif args.stage == "fast-qc":
        fast_qc(root, args.device)
    elif args.stage == "stage1":
        if args.case is None:
            parser.error("stage1 需要 --case")
        directory = root / "stage1" / args.case
        directory.mkdir(parents=True, exist_ok=True)
        # 允许双卡队列补位，单组的 Adam 状态和数组只由一个进程写入。
        with (directory / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_stage1(root, args.case, args.device)
    elif args.stage == "stage2":
        run_stage2(root, args.device)
    else:
        report(root)


if __name__ == "__main__":
    main()
