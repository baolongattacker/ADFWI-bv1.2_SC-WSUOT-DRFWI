"""S4 四层介质扩孔径验证。由独立监督器依次体检、诊断和反演。"""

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
import subprocess
import sys
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import butter, correlate, resample_poly, sosfilt
import torch

import run_sc_wsuot_wide as wide
from run_sc_wsuot_ablation import ScaledGrid

imaging, small = wide.imaging, wide.small
REPO = Path(__file__).resolve().parents[2]
SOURCES = np.arange(50., 4751., 100.)
RECEIVERS = np.arange(0., 4776., 25.)
LAYERS = (0., 175., 425., 650., 800.)
SPEEDS = (1950., 2450., 2900., 3250.)
CASES = ("cnn_l2", "cnn_ws_duot")
BANDS = (12, 18, 28)
SCHEDULE = ((12, 40), (18, 50), (28, 60))
BATCH = 2
PILOT = np.array([0, 15, 32, 47])
DEPTHS = ((2400., 100.), (2400., 550.), (2400., 725.), (1800., 725.), (3000., 725.))
STAGE1_MASK_MIN = 600.
MODEL_DEFINITION = "split_pml_half_cell_compressibility"


def digest(path):
    """返回文件内容 SHA256，分块读取大炮集。"""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def grid(fine=False, geometry="C", shots=None):
    """返回物理坐标 m、时间 s、炮检索引及 [z,x] 速度 m/s 和密度 kg/m³。"""
    spacing, dt = (6.25, .00075) if fine else (12.5, .0015)
    left, width = (800., 3200.) if geometry == "A" else (0., 4800.)
    nx, nz = round(width / spacing), round(800. / spacing)
    x, z = left + spacing * np.arange(nx), spacing * np.arange(nz)
    sx, rx = (SOURCES, RECEIVERS) if geometry == "C" else (SOURCES[8:40], RECEIVERS[32:160])
    if shots is not None:
        sx = sx[shots]
    source_x = np.rint((sx - left) / spacing).astype(int)
    receiver_x = np.rint((rx - left) / spacing).astype(int)
    np.testing.assert_array_equal(x[source_x], sx)
    np.testing.assert_array_equal(x[receiver_x], rx)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    anomaly = ((zz - 300.) / 87.5) ** 2 + ((xx - 2600.) / 125.) ** 2 <= 1.
    truth = np.select([zz < 175., zz < 425., zz < 650.], SPEEDS[:3], default=SPEEDS[3])
    # 界面穿过压力节点的控制体中心。密度恒定时，平均压缩率等价于平均 1/Vp²。
    for depth, above, below in zip(LAYERS[1:-1], SPEEDS[:-1], SPEEDS[1:]):
        effective_vp = (0.5 / above**2 + 0.5 / below**2)**-0.5
        truth[zz == depth] = effective_vp
    truth[anomaly] += 350.
    initial = 1350. + 1000. * np.clip(zz / 787.5, 0., 1.)
    nt = round(4.2 / dt) + 1
    cfg = dict(nx=nx, nz=nz, dx_m=spacing, dz_m=spacing, dt_s=dt, nt=nt, nabc=round(500. / spacing),
               abc_type="split_pml",
               source_f0_hz=15., source_delay_s=.20, acquisition_z=round(25. / spacing),
               vp_bound_m_s=[1300., 3300.], z_start_m=0., x_start_m=left)
    return dict(x_m=x, z_m=z, source_x=source_x, receiver_x=receiver_x, source_m=sx, receiver_m=rx,
                t=np.arange(nt) * dt, offset_m=abs(sx[:, None] - rx), vp_true=truth.astype(np.float32),
                vp_init=initial.astype(np.float32), rho=np.full((nz, nx), 2000., dtype=np.float32),
                anomaly=anomaly), cfg


def propagated(vp, data, cfg, source, device, energy=False):
    """逐两炮正演，返回 [炮,时间,道] 压力及可选的累计源波场能量。"""
    model = imaging.make_model(vp, data["rho"], cfg, device)
    prop = imaging.make_propagator(model, imaging.make_survey(data, cfg, source), device, config=cfg)
    prop.record_velocity = False
    pressure = np.empty((len(data["source_x"]), cfg["nt"], len(data["receiver_x"])), dtype=np.float32)
    contributions = []
    with torch.no_grad():
        for start in range(0, len(pressure), BATCH):
            ids = np.arange(start, min(start + BATCH, len(pressure)))
            fields = prop.forward(shot_index=ids, checkpoint_segments=0)
            pressure[ids] = fields["p"].cpu().numpy()
            if energy:
                contributions.append(fields["forward_wavefield_p"].cpu().numpy())
    if not np.isfinite(pressure).all():
        raise RuntimeError("正演压力含非有限值")
    return pressure, contributions


def filter_band(source, dt, high, axis=-1):
    """同一因果 Butterworth 带通作用于子波和压力，频率 Hz。"""
    return sosfilt(butter(4, [6., high], fs=1 / dt, btype="bandpass", output="sos"), source, axis=axis)


def source_trace(cfg, high=None, gain=1.):
    """Ricker 点源离散项，12.5 m 网格作为单位面积源强参考。"""
    _, pulse = small.wavelet(cfg["nt"], cfg["dt_s"], 15., t0=.2)
    pulse *= (12.5 / cfg["dx_m"]) ** 2 * gain
    return pulse if high is None else filter_band(pulse, cfg["dt_s"], high)


def prepare(root, device, smoke=False):
    """由细网格原始观测生成共同频带，保存粗/细炮集、源和指纹。"""
    if (root / "inputs.json").exists():
        load_inputs(root, smoke)
        return
    root.mkdir(parents=True, exist_ok=True)
    fine, cfg = grid(True, shots=PILOT if smoke else None)
    raw, _ = propagated(fine["vp_true"], fine, cfg, source_trace(cfg), device)
    gain = 1. / small.rms(filter_band(raw, cfg["dt_s"], 28, axis=1))
    if not math.isfinite(gain) or gain <= 0:
        raise RuntimeError("无有效观测振幅供统一定标")
    filenames = []
    for high in BANDS:
        pressure = (filter_band(raw, cfg["dt_s"], high, axis=1) * gain).astype(np.float32)
        pulse = source_trace(cfg, high, gain)
        small.save_npz(root / f"fine_{high}.npz", pressure=pressure, source=pulse)
        filenames.append(f"fine_{high}.npz")
        if high == 12:
            # 抗混叠的线性相位 FIR 对压力与子波使用相同时间采样原点。
            down = resample_poly(pressure, 1, 2, axis=1, padtype="constant").astype(np.float32)
            coarse_pulse = resample_poly(pulse, 1, 2, padtype="constant") / 4.
            small.save_npz(root / "coarse_12.npz", pressure=down, source=coarse_pulse)
            filenames.append("coarse_12.npz")
    provenance = dict(smoke=smoke, model_definition=MODEL_DEFINITION, seed=small.SEED, common_gain=gain,
                      coarse=grid()[1], fine=cfg,
                      source_positions_m=fine["source_m"].tolist(), receiver_positions_m=fine["receiver_m"].tolist(),
                      source_area_reference_dx_m=12.5, data_sha256={f: digest(root / f) for f in filenames})
    small.save_json(root / "inputs.json", provenance)


def load_inputs(root, smoke=False):
    """验证冻结炮集与运行模式，再返回配置和数据指纹。"""
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    if inputs.get("model_definition") != MODEL_DEFINITION:
        raise RuntimeError("原炮集采用不同边界或界面定义，Split-PML 验证须使用新运行目录")
    if inputs["smoke"] != smoke:
        raise RuntimeError("冒烟炮集和正式炮集目录不能混用")
    for name, expected in inputs["data_sha256"].items():
        if digest(root / name) != expected:
            raise RuntimeError(f"炮集指纹不符 {name}")
    return inputs


def band_inputs(root, fine, high, smoke=False):
    """读入指定离散网格和频带，对应固定物理炮检点。"""
    data, cfg = grid(fine, shots=PILOT if smoke else None)
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    if (inputs.get("model_definition") != MODEL_DEFINITION or inputs["smoke"] != smoke or
            inputs["fine" if fine else "coarse"] != cfg):
        raise RuntimeError("炮集的物理模型和运行配置不相容")
    with np.load(root / f"{'fine' if fine else 'coarse'}_{high}.npz") as archive:
        obs, source = archive["pressure"], archive["source"]
    expected = (len(data["source_x"]), cfg["nt"], len(data["receiver_x"]))
    if obs.shape != expected or source.shape != (cfg["nt"],):
        raise RuntimeError(f"炮集或子波维度错误，期望 {expected}")
    return data, cfg, obs, source


def select_shots(data, indices):
    """抽取同物理网格下指定炮及偏移距，保留接收线。"""
    return dict(data, **{key: data[key][indices] for key in ("source_x", "source_m", "offset_m")})


def relative_error(value, reference):
    """返回相对 L2 差，零基准须由调用方单独检查。"""
    return small.rms(np.asarray(value) - reference) / max(small.rms(reference), 1.e-30)


def travel_times(offsets):
    """用25 m炮检深度和四层真值计算首波、650 m反射及参考反射走时 s。"""
    thickness = np.array([150., 250., 225.])
    velocities = np.array(SPEEDS)
    arrivals = [offsets / velocities[0]]
    critical, intercepts, reflections = [], [], []
    for layer in (1, 2, 3):
        speed = velocities[:layer]
        thick = thickness[:layer]
        sine = speed / velocities[layer]
        cosine = np.sqrt(1. - sine ** 2)
        critical.append(float(2 * np.sum(thick * sine / cosine)))
        intercepts.append(float(2 * np.sum(thick * cosine / speed)))
        arrivals.append(np.where(offsets >= critical[-1], intercepts[-1] + offsets / velocities[layer], np.inf))
        # 用射线参数采样走时曲线，炮检同深时双程横距与双程走时分别求和。
        p = np.linspace(0., .99999 / speed[-1], 32769)
        angles = p[:, None] * speed
        normal = np.sqrt(1. - angles ** 2)
        x = 2. * np.sum(thick * angles / normal, axis=1)
        t = 2. * np.sum(thick / (speed * normal), axis=1)
        reflections.append(np.interp(offsets, x, t, right=np.nan))
    crossover = (intercepts[-1] - intercepts[-2]) / (1 / velocities[-2] - 1 / velocities[-1])
    return np.min(arrivals, axis=0), reflections, critical[-1], float(crossover)


def wave_qc(obs, syn, data, cfg, source, high):
    """固定观测波组窗计算毫秒时差、相关、有效频率及逐偏移未解决率。"""
    dt, nt = cfg["dt_s"], cfg["nt"]
    first, reflections, critical, crossover = travel_times(data["offset_m"])
    basement = reflections[-1]
    isolated = (abs(first - basement) >= .145) & (abs(reflections[-2] - basement) >= .145)
    offsets = data["offset_m"]
    bins = ((0., 600.), (600., critical), (critical, crossover), (crossover, float("inf")))
    source_peak = np.argmax(np.abs(source)) * dt
    result, arrays = {}, {}
    for name, arrivals, eligible in (("first", first, np.ones(first.shape, bool)), ("basement", basement, isolated)):
        ref_ok = np.zeros(first.shape, bool)
        lag = np.full(first.shape, np.nan)
        chi = np.full(first.shape, np.nan)
        score = np.full(first.shape, np.nan)
        reference_error = np.full(first.shape, np.nan)
        for shot, receiver in np.argwhere(eligible & np.isfinite(arrivals)):
            center = round((arrivals[shot, receiver] + source_peak) / dt)
            a, b = center - round(.060 / dt), center + round(.085 / dt) + 1
            if a < 0 or b > nt:
                continue
            trace = obs[shot, :, receiver].astype(np.float64)
            ref = trace[a:b]
            norm = np.linalg.norm(ref)
            if norm < 1.e-3 * max(np.linalg.norm(trace), 1.e-25):
                continue
            power = abs(np.fft.rfft(ref * np.hanning(len(ref)), n=2048)) ** 2
            frequencies = np.fft.rfftfreq(2048, dt)
            band = (frequencies >= 6.) & (frequencies <= high)
            if power[band].sum() <= 0:
                continue
            f_eff = float(np.dot(frequencies[band], power[band]) / power[band].sum())
            ref_ok[shot, receiver] = True
            lo, hi = max(0, a-round(.20/dt)), min(nt, b+round(1.8/dt))
            trial = syn[shot, lo:hi, receiver].astype(np.float64)
            denom = norm * np.sqrt(np.maximum(np.convolve(trial ** 2, np.ones(len(ref)), mode="valid"), 0.))
            corr = correlate(trial, ref, mode="valid") / np.maximum(denom, 1.e-30)
            corr[denom < norm ** 2 * 1.e-5] = -1.
            index = int(corr.argmax())
            score[shot, receiver] = corr[index]
            reference_error[shot, receiver] = relative_error(syn[shot, a:b, receiver], ref)
            if 0 < index < len(corr)-1 and corr[index] >= .55:
                lag[shot, receiver] = (lo + index - a) * dt
                chi[shot, receiver] = 2. * f_eff * abs(lag[shot, receiver])
        groups = [(str(index), (offsets >= lo) & (offsets < hi)) for index, (lo, hi) in enumerate(bins)]
        groups.append(("all", np.ones(offsets.shape, bool)))
        result[name] = {}
        for label, group in groups:
            refs = group & ref_ok
            matched = refs & np.isfinite(chi)
            count = int(refs.sum())
            missing = count - int(matched.sum())
            skipped = int((matched & (chi >= 1.)).sum())
            result[name][label] = dict(traces=int(group.sum()), reference=count, matched=int(matched.sum()),
                                        low_correlation=int((refs & (score < .55)).sum()), unmatched=missing,
                                        cycle_risk=skipped, unresolved_fraction=(missing+skipped)/count if count else None,
                                        median_abs_lag_ms=float(np.median(abs(lag[matched]))*1000.) if matched.any() else None)
        arrays.update({f"{name}_lag_s": lag, f"{name}_chi": chi, f"{name}_ref_ok": ref_ok,
                       f"{name}_window_relative_error": reference_error, f"{name}_score": score})
    result.update(critical_offset_m=critical, crossover_offset_m=crossover)
    return result, arrays


def numerical_qc(root, device, smoke=False):
    """三炮检查回放、采样、边界、尾波和共同炮集离散误差。"""
    meta = load_inputs(root, smoke)
    qc = {"data_sha256": meta["data_sha256"], "bands": {}}
    for fine, high in [(False, 12)] + [(True, band) for band in BANDS]:
        data, cfg, obs, source = band_inputs(root, fine, high, smoke)
        indices = np.array([0, len(obs)//2, len(obs)-1])
        local = select_shots(data, indices)
        pressure, _ = propagated(local["vp_true"], local, cfg, source, device)
        time_axis = np.fft.rfftfreq(16384, cfg["dt_s"])
        power = abs(np.fft.rfft(source, 16384)) ** 2
        f99 = float(time_axis[np.searchsorted(np.cumsum(power), .99*power.sum())])
        ppw, cfl = 1300./(f99*cfg["dx_m"]), 3300.*cfg["dt_s"]/cfg["dx_m"]
        reference, _ = propagated(local["vp_true"], local, dict(cfg, nabc=2*cfg["nabc"]), source, device)
        boundary_error = relative_error(pressure, reference)
        duration = dict(cfg, nt=cfg["nt"] + round(1.2/cfg["dt_s"]))
        tail_fraction = 0.
        prefix_error = 0.
        for vp in (local["vp_true"], local["vp_init"]):
            long, _ = propagated(vp, local, duration, np.pad(source, (0, duration["nt"]-cfg["nt"])), device)
            tail_fraction = max(tail_fraction, float(np.sum(long[:, cfg["nt"]:]**2, dtype=np.float64) /
                                                     max(np.sum(long**2, dtype=np.float64), 1.e-30)))
            prefix, _ = propagated(vp, local, cfg, source, device)
            prefix_error = max(prefix_error, relative_error(long[:, :cfg["nt"]], prefix))
        entry = dict(f99_hz=f99, ppw=ppw, cfl_axial=cfl, pml_relative_error=boundary_error,
                     tail_energy_fraction=tail_fraction, prefix_error=prefix_error)
        passed = ppw >= 6. and cfl < .5 and boundary_error < .01 and tail_fraction < .01 and prefix_error < 1.e-5
        if fine:
            entry["replay_error"] = relative_error(pressure, obs[indices])
            passed &= entry["replay_error"] < 1.e-4
        else:
            # 同网格滤波等价性与跨网格误差分别验收。
            raw, _ = propagated(local["vp_true"], local, cfg, source_trace(cfg, gain=meta["common_gain"]), device)
            causal_src = source_trace(cfg, 12, meta["common_gain"])
            filtered, _ = propagated(local["vp_true"], local, cfg, causal_src, device)
            entry["replay_error"] = relative_error(filtered, filter_band(raw, cfg["dt_s"], 12, axis=1))
            _, windows = wave_qc(obs[indices], pressure, local, cfg, source, high)
            valid = windows["first_ref_ok"]
            chi = windows["first_chi"][valid]
            entry["shared_window_reference"] = int(valid.sum())
            entry["shared_window_relative_error"] = float(np.sqrt(np.mean(windows["first_window_relative_error"][valid]**2))) if valid.any() else None
            entry["shared_quarter_cycle_fraction"] = float((chi < .5).mean()) if valid.any() else 0.
            passed &= (entry["replay_error"] < 1.e-4 and valid.any() and entry["shared_window_relative_error"] <= .15
                       and entry["shared_quarter_cycle_fraction"] >= .90)
            # 均匀上界介质独立检查粗细源幅标及频散，避免分层误差掩盖点源标度错误。
            fine_data, fine_cfg, _, fine_source = band_inputs(root, True, 12, smoke)
            fine_local = select_shots(fine_data, indices)
            fine_uniform, _ = propagated(np.full_like(fine_local["vp_true"], 3300.), fine_local, fine_cfg, fine_source, device)
            coarse_uniform, _ = propagated(np.full_like(local["vp_true"], 3300.), local, cfg, source, device)
            uniform_ref = resample_poly(fine_uniform, 1, 2, axis=1, padtype="constant")
            entry["uniform_cross_grid_error"] = relative_error(coarse_uniform, uniform_ref)
            passed &= entry["uniform_cross_grid_error"] <= .15
        entry["passed"] = bool(passed)
        qc["bands"][f"{'fine' if fine else 'coarse'}_{high}"] = entry
        small.save_json(root / "numerical_qc.json", qc)
        print(f"数值体检 {'fine' if fine else 'coarse'} {high} Hz {entry}", flush=True)
        if not passed:
            raise RuntimeError("数值体检未通过，详情见 numerical_qc.json")
    qc["passed"] = True
    small.save_json(root / "numerical_qc.json", qc)


def geometry_qc(root, device):
    """比较 A/B/C 局部速度方向 Jacobian，B 由 C 的共同物理道抽取。"""
    if not json.loads((root / "numerical_qc.json").read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("几何诊断要求本次数据已通过数值体检")
    cfg_c, source = None, None
    meta = load_inputs(root)
    result = {}
    energy_fields = {}
    for geometry in ("A", "C"):
        data, cfg = grid(geometry=geometry)
        # 三组使用同一粗网格源和相同公共振幅，供扩域/孔径的因果对照。
        if cfg_c is None:
            cfg_c = cfg
            source = source_trace(cfg_c, 12, meta["common_gain"])
        _, batches = propagated(data["vp_true"], data, cfg, source, device, energy=True)
        energy_fields[geometry] = np.sum(batches, axis=0, dtype=np.float64)
        if geometry == "C":
            energy_fields["B"] = np.sum(batches[4:20], axis=0, dtype=np.float64)
        zz, xx = np.meshgrid(data["z_m"], data["x_m"], indexing="ij")
        for x, z in DEPTHS:
            radius = np.sqrt(((xx-x)/100.)**2 + ((zz-z)/37.5)**2)
            dv = (.5+.5*np.cos(np.pi*np.minimum(radius, 1.))).astype(np.float32)
            results = {}
            for amplitude in (10., 20.):
                plus, _ = propagated(data["vp_true"]+amplitude*dv, data, cfg, source, device)
                minus, _ = propagated(data["vp_true"]-amplitude*dv, data, cfg, source, device)
                results[amplitude] = (plus-minus)/(2.*amplitude)
            comparisons = [(geometry, results[10.], results[20.], data["offset_m"])]
            if geometry == "C":
                section = np.s_[8:40, :, 32:160]
                comparisons.append(("B", results[10.][section], results[20.][section], data["offset_m"][8:40, 32:160]))
            for name, response, larger, offset in comparisons:
                linearity = relative_error(larger, response)
                trace_energy = np.sum(response.astype(np.float64)**2, axis=1) * cfg["dt_s"]
                _, _, _, xover = travel_times(offset)
                bands = {"all": np.ones(offset.shape, bool), "ultralong": offset >= xover}
                if name == "C":
                    added = np.ones(offset.shape, bool)
                    added[8:40, 32:160] = False
                    bands.update(common=~added, added_ultralong=added & (offset >= xover))
                sensitivity = {}
                for key, mask in bands.items():
                    count = int(mask.sum())
                    total = float(trace_energy[mask].sum())
                    sensitivity[key] = dict(traces=count, total_norm=math.sqrt(total),
                                             per_trace_norm=math.sqrt(total/count) if count else None)
                result.setdefault(name, {})[f"{x:g},{z:g}"] = dict(relative_difference=linearity, sensitivity=sensitivity)
                small.save_json(root/"geometry.json", dict(passed=False, records=result))
                if not np.isfinite(linearity) or linearity > .05:
                    raise RuntimeError(f"GEO-{name} ({x:g},{z:g}) 两扰动幅度不在线性区")
        print(f"GEO-{geometry} 方向灵敏度完成", flush=True)
    small.save_npz(root / "geometry_illumination.npz", **energy_fields)
    small.save_json(root / "geometry.json", dict(passed=True, records=result))


def region_masks(data):
    """返回分层、全域、核心及核心三分区的物理掩码。"""
    x, z = data["x_m"], data["z_m"]
    core = (x >= 1600.) & (x < 3200.)
    masks = {"full": np.ones(data["vp_true"].shape, bool), "core": np.broadcast_to(core, data["vp_true"].shape)}
    for top, bottom in zip(LAYERS[:-1], LAYERS[1:]):
        masks[f"core_{top:g}_{bottom:g}"] = ((z >= top) & (z < bottom))[:, None] & core
    for name, left, right in zip(("left", "middle", "right"), np.linspace(1600, 3200, 4)[:-1], np.linspace(1600, 3200, 4)[1:]):
        masks[name] = np.broadcast_to((x >= left) & (x < right), data["vp_true"].shape)
    return masks


def model_metrics(vp, data, masks):
    """速度 m/s、界面深度 m、以真值归一的速度相对 L2。"""
    error = vp - data["vp_true"]
    stats = {name: dict(rmse_m_s=small.rms(error[mask]), bias_m_s=float(error[mask].mean()),
                        relative_l2=small.rms(error[mask])/small.rms(data["vp_true"][mask]))
             for name, mask in masks.items()}
    z = data["z_m"]
    profile = np.median(vp[:, masks["core"][0]], axis=1)
    # 用过渡行两侧的速度差拾取界面，跳变幅度采用排除过渡行的对称物理窗。
    interface_z = z[1:-1]
    jumps = profile[2:] - profile[:-2]
    interfaces = {}
    for depth in LAYERS[1:-1]:
        near = np.flatnonzero(abs(interface_z-depth) <= 75.)
        picked = near[np.argmax(jumps[near])]
        jump = profile[(z > depth) & (z <= depth+50.)].mean() - profile[(z >= depth-50.) & (z < depth)].mean()
        interfaces[str(int(depth))] = dict(depth_m=float(interface_z[picked]), error_m=float(interface_z[picked]-depth), jump_m_s=float(jump))
    anomaly = data["anomaly"]
    host = masks["core_175_425"] & ~anomaly
    return dict(regions=stats, interfaces=interfaces, anomaly_rmse_m_s=small.rms(error[anomaly]),
                anomaly_contrast_m_s=float(vp[anomaly].mean()-vp[host].mean()))


def tv_value(vp, cfg):
    """以原 SmoothTV 差分定义计惩罚，深度单元中心425–800 m平滑降至0.25。"""
    cell_depth = (np.arange(cfg["nz"]-1)+.5)*cfg["dz_m"]
    fraction = np.clip((cell_depth-425.)/375., 0., 1.)
    taper = 1.-.75*fraction**2*(3.-2.*fraction)
    dx = vp[:-1, 1:]-vp[:-1, :-1]
    dz = vp[1:, :-1]-vp[:-1, :-1]
    delta = imaging.TV_DELTA_M_S
    local = (dx.square()+dz.square()+delta**2).sqrt()-delta
    weight = torch.as_tensor(taper[:, None], device=vp.device, dtype=vp.dtype)
    return imaging.TV_WEIGHT*(weight*local).sum()/1000.


class Inversion:
    """原生压力传播与 PyTorch 伴随，按确定炮序累计后才执行一次 Adam。"""

    def __init__(self, vp, data, cfg, obs, source, device, loss_kind, stage1):
        self.cfg, self.data, self.device = cfg, data, device
        trainable = stage1
        self.network = wide.make_network(vp.shape, device) if stage1 else None
        if trainable:
            self.model = imaging.make_model(vp, data["rho"], cfg, device, network=self.network, trainable=True)
        else:
            self.model = ScaledGrid(vp, data["rho"], cfg, np.ones((cfg["nz"], 1), np.float32), device)
        self.prop = imaging.make_propagator(self.model, imaging.make_survey(data, cfg, source), device, config=cfg)
        self.prop.record_velocity = False
        self.obs = torch.as_tensor(obs, device=device)
        self.batches = []
        self.segments = 24 if cfg["dx_m"] == 12.5 else 48
        for start in range(0, len(obs), BATCH):
            ids = np.arange(start, min(len(obs), start+BATCH))
            mask = data["offset_m"][ids] >= STAGE1_MASK_MIN if stage1 else np.ones((len(ids), obs.shape[2]), bool)
            loss = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
            if loss_kind == "ws":
                # 每个固定炮批持有自己的观测自项缓存；切除道按原目标函数排除。
                loss = imaging.Misfit_WS_dUOT(cfg["dt_s"], **wide.WS_CONFIG, cache_observed=True, trace_mask=mask)
            self.batches.append((ids, torch.as_tensor(mask[:, None, :], device=device), loss))

    def data_gradient(self):
        """累积物理Vp梯度、参数梯度与光照，不在单炮批内部更新参数。"""
        self.model.zero_grad(set_to_none=True)
        g = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(g)
        objective = 0.
        for ids, mask, loss in self.batches:
            wavefield = self.prop.forward(shot_index=ids, checkpoint_segments=self.segments)
            self.model.vp.retain_grad()
            value = loss.forward(wavefield["p"]*mask, self.obs[ids]*mask)
            if not torch.isfinite(value):
                raise RuntimeError("数据目标含非有限值")
            value.backward()
            g += self.model.vp.grad.detach()
            energy += wavefield["forward_wavefield_p"].detach()
            objective += float(value.detach())
        if not torch.isfinite(g).all():
            raise RuntimeError("物理梯度非有限")
        return g, energy, objective

    def step(self, optimizer, coefficient):
        """组合一次 TV，冻结密度并在原速度边界内做一次物理更新。"""
        before = self.model.get_model("vp").copy()
        gd, energy, data_value = self.data_gradient()
        self.model.forward()
        gt = torch.zeros_like(gd)
        tv = gd.new_zeros(())
        if coefficient:
            self.model.vp.retain_grad()
            tv = coefficient*tv_value(self.model.vp, self.cfg)
            tv.backward()
            gt = self.model.vp.grad.detach()
        gtotal = gd+gt
        if self.network is None:
            # ScaledGrid投影钩子使用总物理梯度，Adam参数梯度由链式反传已累计。
            self.model.vp.grad = gtotal
            expected_u_grad = self.model.scale * gtotal
            chain_error = float((self.model.u.grad-expected_u_grad).norm()/expected_u_grad.norm().clamp_min(1.e-30))
            if chain_error >= 1.e-5:
                raise RuntimeError(f"链式反传参数梯度与缩放物理梯度的相对差 {chain_error:.3g}")
        for p in self.model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError("参数梯度非有限")
        optimizer.step()
        self.model.forward()
        after = self.model.get_model("vp").copy()
        if not np.isfinite(after).all() or after.min() < 1299.999 or after.max() > 3300.001:
            raise RuntimeError("实际Vp更新非有限或投影失败")
        fields = dict(g_data=gd.cpu().numpy(), g_tv=gt.cpu().numpy(), g_total=gtotal.cpu().numpy(),
                      illumination=energy.cpu().numpy(), delta_vp=after-before)
        return after, data_value, float(tv.detach()), fields


def make_optimizer(trainer, rate, updates, stage1):
    """生成固定 Adam 及明确步长调度，单位为对应参数的更新单位。"""
    optimizer = torch.optim.Adam(trainer.model.parameters(), lr=rate)
    if stage1:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 50, gamma=.75)
    else:
        optimizer.register_step_post_hook(trainer.model.after_update)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=1.5)
    return optimizer, scheduler


def gradients_by_region(fields, masks):
    """保存物理梯度竞争的无量纲比例/余弦及实际速度步长 m/s。"""
    result = {}
    for name, mask in masks.items():
        a, b = fields["g_data"][mask].astype(np.float64), fields["g_tv"][mask].astype(np.float64)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        result[name] = dict(tv_data_ratio=float(nb/na) if na else None,
                            cosine=float(np.dot(a,b)/(na*nb)) if na and nb else None,
                            delta_vp_rms_m_s=small.rms(fields["delta_vp"][mask]))
    return result


def train(root, output, vp, case, fine, high, updates, device, stage1=False, rate=8., coefficient=0., smoke=False):
    """执行固定更新预算，逐轮输出诊断，每五轮原子写优化器和速度检查点。"""
    output.mkdir(parents=True, exist_ok=True)
    data, cfg, obs, source = band_inputs(root, fine, high, smoke)
    masks = region_masks(data)
    manifest = json.loads((root/"inputs.json").read_text(encoding="utf-8"))
    recipe = dict(seed=small.SEED, case=case, fine=fine, band=[6, high], iterations=updates, lr=rate,
                  tv_coefficient=coefficient, source=manifest["data_sha256"], shots=len(obs), batch=BATCH,
                  initial_vp_sha256=hashlib.sha256(vp.tobytes()).hexdigest())
    wide.validate_recipe(output/"recipe.json", recipe)
    if (output/"metrics.json").exists():
        with np.load(output/"final.npz") as archive:
            return archive["vp"]
    torch.cuda.set_device(device)
    free_memory,_ = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    trainer = Inversion(vp, data, cfg, obs, source, device, "ws" if stage1 and case == CASES[1] else "l2", stage1)
    np.testing.assert_array_equal(trainer.model.get_model("vp"), vp)
    optimizer, scheduler = make_optimizer(trainer, rate, updates, stage1)
    path = output/"checkpoint.pt"
    history = []
    start = 0
    if path.exists():
        checkpoint = torch.load(path, map_location=device)
        if checkpoint["recipe"] != recipe:
            raise RuntimeError("检查点与当前反演配方不符")
        trainer.model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        trainer.model.forward()
        vp = trainer.model.get_model("vp").copy()
        np.testing.assert_allclose(vp, checkpoint["vp"], rtol=0., atol=.005)
        start, history = checkpoint["update"], checkpoint["history"]
    if start < updates and stage1 and not smoke:
        small.save_json(output/"started.json",dict(pid=os.getpid(),device=device,next_update=start+1,
                         total_updates=updates,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    label = "冒烟" if smoke else "正式反演"
    print(f"{label} {output}，从第 {start+1} 轮开始，共 {updates} 轮。", flush=True)
    for step in range(start, updates):
        tick = time.monotonic()
        vp, loss, tv, fields = trainer.step(optimizer, coefficient)
        record = dict(update=step+1, loss_data=loss, loss_tv=tv, lr=optimizer.param_groups[0]["lr"],
                      seconds=time.monotonic()-tick, model=model_metrics(vp,data,masks),
                      gradient=gradients_by_region(fields,masks))
        history.append(record)
        scheduler.step()
        if step == 0 or (step+1)%5 == 0 or step+1 == updates:
            temp = path.with_suffix(".pt.tmp")
            torch.save(dict(recipe=recipe, model=trainer.model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), vp=vp, history=history, update=step+1), temp)
            temp.replace(path)
            small.save_json(output/"history.json", {"updates": history})
            small.save_npz(output/"last_gradients.npz", **fields)
        print(f"{output.name} {step+1}/{updates} loss={loss:.6g} dt={record['seconds']:.2f}s", flush=True)
    del trainer, optimizer, scheduler
    syn, _ = propagated(vp, data, cfg, source, device)
    arrivals, arrays = wave_qc(obs,syn,data,cfg,source,high)
    small.save_npz(output/"final.npz", vp=vp, p_syn=syn, **arrays)
    stats = model_metrics(vp, data, masks)
    peak = torch.cuda.max_memory_reserved(device)
    stats.update(updates=len(history), arrivals=arrivals, pressure_relative_rms=relative_error(syn,obs),
                 device=device, free_device_bytes_before=free_memory, peak_reserved_bytes=peak)
    if smoke and peak >= .8*free_memory:
        small.save_json(output/"failed_resource_qc.json",stats)
        raise RuntimeError("本组冒烟峰值显存超过当前空闲量的80%")
    small.save_json(output/"metrics.json", stats)
    return vp


def calibration(root, models, fine, high, device, smoke=False, *, folder):
    """给两组同频段标定共同TV系数，核心深部合并梯度比1.25%。"""
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"tv_calibration.json"
    starting = [hashlib.sha256(vp.tobytes()).hexdigest() for vp in models]
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["starting_models"] != starting:
            raise RuntimeError("TV标定与当前两组起始模型不符")
        return saved["coefficient"]
    data,cfg,obs,source = band_inputs(root,fine,high,smoke)
    mask = (data["z_m"][:, None] >= 425.) & region_masks(data)["core"]
    data_norm_sq, tv_norm_sq = 0., 0.
    for vp in models:
        trainer = Inversion(vp,data,cfg,obs,source,device,"l2",False)
        gradient, _, _ = trainer.data_gradient()
        q = torch.as_tensor(vp,device=device).requires_grad_()
        tv_grad, = torch.autograd.grad(tv_value(q,cfg),q)
        data_norm_sq += float(gradient[mask].double().square().sum())
        tv_norm_sq += float(tv_grad[mask].double().square().sum())
        del trainer
    if min(data_norm_sq,tv_norm_sq) <= 0 or not math.isfinite(data_norm_sq+tv_norm_sq):
        raise RuntimeError("深部梯度退化，不能标定TV系数")
    coefficient = .0125*math.sqrt(data_norm_sq/tv_norm_sq)
    small.save_json(path,dict(starting_models=starting,coefficient=coefficient,
                             data_norm_sq=data_norm_sq,tv_norm_sq=tv_norm_sq,target_ratio=.0125))
    return coefficient


def cnn_rate(root, device, smoke=False):
    """用同一CNN初值测量两组实际Adam首步，在需要时共同减小学习率一次。"""
    path = root/"cnn_calibration.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not previous.get("passed"):
            raise RuntimeError("已有CNN首步标定未通过")
        return previous["lr"]
    data,cfg,obs,source = band_inputs(root,False,12,smoke)
    mask = region_masks(data)["core"]
    def measure(rate):
        values = []
        for loss in ("l2", "ws"):
            trainer = Inversion(data["vp_init"],data,cfg,obs,source,device,loss,True)
            optimizer,_ = make_optimizer(trainer,rate,100,True)
            _,_,_,fields = trainer.step(optimizer,0.)
            values.append(small.rms(fields["delta_vp"][mask]))
        return values
    initial = measure(1.e-4)
    rate = 1.e-4*min(1.,8./max(max(initial),1.e-30))
    final = initial if rate == 1.e-4 else measure(rate)
    passed = min(final) > 0 and max(final) <= 8.001
    small.save_json(path, dict(initial_rms_m_s=initial, final_rms_m_s=final, lr=rate, passed=passed))
    if not passed:
        raise RuntimeError("CNN首步标定失败")
    return rate


def final_model(folder):
    """读取已完成模型的Vp(m/s)，未发布指标时视为未完成。"""
    if not (folder/"metrics.json").is_file():
        raise RuntimeError(f"缺少完成标志 {folder}")
    with np.load(folder/"final.npz") as archive:
        return archive["vp"]


def regrid(vp):
    """粗网格速度映射到细网格，末端半格使用最近坐标的延拓值。"""
    coarse,_ = grid()
    fine,_ = grid(True)
    zz,xx = np.meshgrid(np.minimum(fine["z_m"],coarse["z_m"][-1]),
                         np.minimum(fine["x_m"],coarse["x_m"][-1]),indexing="ij")
    return RegularGridInterpolator((coarse["z_m"],coarse["x_m"]),vp)(np.stack((zz,xx),axis=-1)).astype(np.float32)


def train_pair(root, folder, models, fine, high, updates, device, **options):
    """同一阶段两个组分别使用独立GPU进程，全部完成后再进入共同门槛。"""
    devices = os.environ.get("S4_CASE_DEVICES", device).split(",")
    if len(devices) == 1:
        return [train(root,folder/case,vp,case,fine,high,updates,device,**options)
                for case,vp in zip(CASES,models)]
    torch.cuda.empty_cache()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(train,root,folder/case,vp,case,fine,high,updates,gpu,**options)
                   for case,vp,gpu in zip(CASES,models,devices)]
        return [future.result() for future in futures]


def stage1(root, device, smoke=False):
    """同一冻结初模、网络随机种子、频带和掩码各跑一组。"""
    if not smoke and not json.loads((root/"geometry.json").read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("未通过几何诊断")
    rate = cnn_rate(root,device,smoke)
    vp = grid()[0]["vp_init"]
    train_pair(root,root/"stage1",[vp,vp],False,12,1 if smoke else 100,
               device,stage1=True,rate=rate,smoke=smoke)


def stage2a(root,device,smoke=False):
    """两组低频、全偏移粗网格L2+TV波形精修。"""
    models = [final_model(root/"stage1"/case) for case in CASES]
    coefficient = calibration(root,models,False,12,device,smoke,folder=root/"stage2a")
    train_pair(root,root/"stage2a",models,False,12,1 if smoke else 50,device,coefficient=coefficient,smoke=smoke)


def stage2b(root,device,smoke=False):
    """按即将进入的频带独立评估各组，通过门控的分支继续升频，未通过的单独停止并记录状态。"""
    models = {case: regrid(final_model(root/"stage2a"/case)) for case in CASES}
    active_cases = list(CASES)
    stopped_cases = {}
    for high,updates in SCHEDULE:
        folder = root/"stage2b"/str(high)
        folder.mkdir(parents=True,exist_ok=True)
        data,cfg,obs,source = band_inputs(root,True,high,smoke)
        records = {}
        case_passed = {}
        for case in active_cases:
            syn,_ = propagated(models[case],data,cfg,source,device)
            arrivals,details = wave_qc(obs,syn,data,cfg,source,high)
            records[case] = arrivals
            small.save_npz(folder/f"{case}_gate_picks.npz",**details)
            case_passed[case] = all(
                stat["reference"] >= 20 and stat["unresolved_fraction"] <= .20
                for stat in (arrivals["first"]["3"], arrivals["basement"]["all"])
            )
        passed = any(case_passed.values())
        for case in active_cases:
            if not case_passed[case] and not smoke:
                stopped_cases[case] = dict(stopped_before_hz=high, arrivals=records[case])
                print(f"{case} 未通过 {high} Hz 门控，独立停止于此阶段，见 {folder/'gate.json'}",flush=True)
        next_active = list(active_cases) if smoke else [c for c in active_cases if case_passed[c]]
        small.save_json(folder/"gate.json", dict(
            passed=passed,
            case_passed=case_passed,
            active_cases=active_cases,
            continuing_cases=next_active,
            stopped_cases=stopped_cases,
            smoke=smoke,
            arrivals=records,
        ))
        if not next_active:
            print(f"所有分组均停在 {high} Hz 之前，见 {folder/'gate.json'}",flush=True)
            return False
        active_models = [models[c] for c in next_active]
        coefficient = calibration(root,active_models,True,high,device,smoke,folder=folder)
        if len(next_active) == len(CASES):
            updated = train_pair(root,folder,active_models,True,high,1 if smoke else updates,device,coefficient=coefficient,smoke=smoke)
            for case,vp in zip(next_active,updated):
                models[case] = vp
        else:
            for case in next_active:
                models[case] = train(root,folder/case,models[case],case,True,high,1 if smoke else updates,device,coefficient=coefficient,smoke=smoke)
        active_cases = next_active
    return True


def derivative_checks(root, device):
    """在四炮粗网格对两种数据梯度、TV和L2分炮累积做数值验证。"""
    data,cfg,obs,source = band_inputs(root,False,12,True)
    vp = data["vp_init"]
    records = {}
    gradients = {}
    for kind in ("l2", "ws"):
        trainer = Inversion(vp,data,cfg,obs,source,device,kind,True)
        gd,_,_ = trainer.data_gradient()
        raw = gd.cpu().numpy()
        gradients[kind] = raw
        direction = raw / max(float(np.abs(raw).max()),1.e-30)
        reference = float(np.sum(raw.astype(np.float64)*direction))

        def value(model):
            pressure,_ = propagated(model,data,cfg,source,device)
            total = 0.
            with torch.no_grad():
                for ids,mask,loss in trainer.batches:
                    syn = torch.as_tensor(pressure[ids],device=device)*mask
                    total += float(loss.forward(syn,trainer.obs[ids]*mask))
            return total

        eps = .5
        finite = (value(vp+eps*direction)-value(vp-eps*direction))/(2*eps)
        difference = abs(reference-finite)/max(abs(reference),1.e-30)
        records[kind] = dict(autodiff=reference, finite_difference=finite, relative_error=difference)
        del trainer
    # 在有界初模上用固定随机方向检查TV标量的方向导数。
    rng = np.random.default_rng(small.SEED)
    q = torch.as_tensor(vp.astype(np.float64),device=device).requires_grad_()
    direction = torch.as_tensor(rng.normal(size=vp.shape),device=device)
    tv_gradient, = torch.autograd.grad(tv_value(q,cfg),q)
    expected = float((tv_gradient*direction).sum())
    h = .001
    observed = float((tv_value(q.detach()+h*direction,cfg)-tv_value(q.detach()-h*direction,cfg))/(2*h))
    records["tv"] = dict(autodiff=expected,finite_difference=observed,relative_error=abs(expected-observed)/max(abs(expected),1.e-30))
    # 使用相同物理初模，对固定逐炮和双炮批的原始梯度独立比较。
    each = fixed_shot_gradient(vp,data,cfg,obs,source,device,np.arange(len(obs)))
    records["shot_accumulation"] = dict(relative_error=relative_error(each, gradients["l2"]))
    passed = all(row["relative_error"] <= .01 for row in records.values()) and records["shot_accumulation"]["relative_error"] < 1.e-5
    devices = os.environ.get("S4_CASE_DEVICES", device).split(",")
    if len(devices) == 2:
        torch.cuda.empty_cache()
        with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
            partial = [pool.submit(fixed_shot_gradient,vp,data,cfg,obs,source,gpu,np.arange(rank,len(obs),2))
                       for rank,gpu in enumerate(devices)]
            actual = partial[0].result()+partial[1].result()
        two_gpu_error = relative_error(actual,each)
        records["fixed_shot_two_gpu"] = dict(relative_error=two_gpu_error,passed=two_gpu_error < 1.e-5,
                                             aggregation="FP64 physical gradient sum")
        passed &= two_gpu_error < 1.e-5
    small.save_json(root/"gradient_qc.json",dict(passed=passed,records=records,case_devices=devices))
    if not passed:
        raise RuntimeError("炮批累积或方向差分未通过，见 gradient_qc.json")


def fixed_shot_gradient(vp,data,cfg,obs,source,device,indices):
    """逐炮原生FP32反传，返回FP64累计的物理速度梯度供单双卡审计。"""
    torch.cuda.set_device(device)
    total = np.zeros_like(vp,dtype=np.float64)
    for index in indices:
        local = select_shots(data,np.array([index]))
        trainer = Inversion(vp,local,cfg,obs[index:index+1],source,device,"l2",True)
        gradient,_,_ = trainer.data_gradient()
        total += gradient.cpu().numpy().astype(np.float64)
    return total


def smoke_run(root,device):
    """用四炮走通所有数据频带和两组接力，只做每阶段一次更新。"""
    root = root/"smoke"
    if (root/"validated.json").is_file():
        if not json.loads((root/"validated.json").read_text(encoding="utf-8")).get("passed"):
            raise RuntimeError("历史冒烟体检未通过")
        return
    if torch.device(device).type == "cuda":
        free_memory,_ = torch.cuda.mem_get_info(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        free_memory = None
    prepare(root,device,True)
    derivative_checks(root,device)
    stage1(root,device,True)
    stage2a(root,device,True)
    stage2b(root,device,True)
    # 从已保存训练状态独立复建一次网络、Adam和调度器，核对物理速度。
    data,cfg,obs,source = band_inputs(root,False,12,True)
    model = Inversion(data["vp_init"],data,cfg,obs,source,device,"l2",True)
    cp = torch.load(root/"stage1"/CASES[0]/"checkpoint.pt",map_location=device)
    optimizer,scheduler = make_optimizer(model,cp["recipe"]["lr"],1,True)
    model.model.load_state_dict(cp["model"])
    optimizer.load_state_dict(cp["optimizer"])
    scheduler.load_state_dict(cp["scheduler"])
    model.model.forward()
    np.testing.assert_allclose(model.model.get_model("vp"),cp["vp"],rtol=0.,atol=.005)
    peak = torch.cuda.max_memory_reserved(device) if free_memory else None
    passed = not free_memory or peak < .8*free_memory
    small.save_json(root/"validated.json",dict(passed=passed,free_device_bytes=free_memory,peak_reserved_bytes=peak))
    if not passed:
        raise RuntimeError("冒烟峰值显存超过当前资源验收上限")


def report(root):
    """汇总已完成阶段、升频结果及两组统一色标速度与逐轮深部曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    completed = {}
    for stage in ("stage1", "stage2a", "stage2b/12", "stage2b/18", "stage2b/28"):
        for case in CASES:
            path = root/stage/case/"metrics.json"
            if path.exists():
                completed[f"{stage}/{case}"] = json.loads(path.read_text(encoding="utf-8"))
    gates = {}
    for high,_ in SCHEDULE:
        path = root/"stage2b"/str(high)/"gate.json"
        if path.exists():
            gates[str(high)] = json.loads(path.read_text(encoding="utf-8"))
    small.save_json(root/"summary.json",dict(completed=completed,gates=gates))
    if not completed:
        return
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for case in CASES:
        histories = []
        for stage in ("stage1","stage2a","stage2b/12","stage2b/18","stage2b/28"):
            path = root/stage/case/"history.json"
            if path.exists():
                histories.extend(json.loads(path.read_text(encoding="utf-8"))["updates"])
        if histories:
            axes[0].plot([h["model"]["regions"]["core_425_650"]["rmse_m_s"] for h in histories],label=case)
            axes[1].plot([h["model"]["regions"]["core_650_800"]["rmse_m_s"] for h in histories],label=case)
            axes[2].plot([h["model"]["interfaces"]["650"]["jump_m_s"] for h in histories],label=case)
    for axis,title in zip(axes,("425–650 m RMSE","650–800 m RMSE","650 m interface jump")):
        axis.set(title=title,xlabel="Update",ylabel="m/s")
        axis.legend()
    fig.savefig(root/"deep_history.png",dpi=150)
    plt.close(fig)
    terminal = []
    for case in CASES:
        keys = [k for k in completed if k.endswith(f"/{case}")]
        if not keys:
            continue
        key = keys[-1]
        model = final_model(root/key)
        truth = grid(model.shape[0]==128)[0]["vp_true"]
        terminal.append((key,model,truth))
    limit = max(float(abs(vp-truth).max()) for _,vp,truth in terminal)
    fig,axes = plt.subplots(2,len(terminal),figsize=(12,5),squeeze=False,layout="constrained")
    for index,(key,vp,truth) in enumerate(terminal):
        a = axes[0,index].imshow(vp,extent=(0,4800,800,0),vmin=1300,vmax=3300)
        b = axes[1,index].imshow(vp-truth,extent=(0,4800,800,0),vmin=-limit,vmax=limit,cmap="RdBu_r")
        axes[0,index].set_title(key)
        axes[1,index].set_xlabel("Distance (m)")
    fig.colorbar(a,ax=axes[0,:],label="Vp (m/s)")
    fig.colorbar(b,ax=axes[1,:],label="Vp error (m/s)")
    fig.savefig(root/"velocity_comparison.png",dpi=150)
    plt.close(fig)


def code_manifest():
    """记录本次入口和本地依赖的版本与指纹，保护后台运行配方。"""
    paths = list((REPO/"ADFWI").rglob("*.py"))
    paths += [Path(__file__),Path(wide.__file__),Path(imaging.__file__),Path(small.__file__),
              Path(__file__).with_name("run_sc_wsuot_ablation.py"),Path(__file__).with_name("sc_wsuot_diag_utils.py")]
    return {str(p.resolve().relative_to(REPO)):digest(p) for p in sorted(set(paths))}


def gpu_inventory():
    """查询本机CUDA设备、显存余量和当前计算作业，保留外部任务。"""
    query = ["nvidia-smi", "--format=csv,noheader,nounits"]
    devices = subprocess.check_output(query+["--query-gpu=index,uuid,name,memory.free,utilization.gpu"],text=True)
    processes = subprocess.check_output(query+["--query-compute-apps=gpu_uuid,pid"],text=True)
    busy = {line.split(",")[0].strip() for line in processes.splitlines() if "," in line}
    return [dict(index=int(i),uuid=u,name=n,free_mib=int(m),util=int(percent),busy=u in busy)
            for i,u,n,m,percent in (map(str.strip,line.split(",")) for line in devices.splitlines())]


def supervise(root, requested_device):
    """独立后台调度，空闲单卡才开跑。失败或波形门槛不通过时保留状态和结果。"""
    lock = (root/".supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path = root/"run_status.json"
    launched = json.loads((root/"submission.json").read_text(encoding="utf-8"))
    validation_only = launched.get("validation_only", False)
    state = dict(pid=os.getpid(), sid=os.getsid(0), run_id=root.name, state="waiting_gpu", phase="allocation",
                 validation_only=validation_only,
                 formal_inversion_started=False, requested_device=requested_device, log=str(root/"run.log"))
    small.save_json(state_path,state)
    gpu_locks = []
    gpu_count = 2 if requested_device == "both" else 1
    try:
        if launched["sources"] != code_manifest():
            raise RuntimeError("等待后源码与提交指纹不一致")
        while len(gpu_locks) < gpu_count:
            selected = []
            for gpu in gpu_inventory():
                if requested_device not in ("auto","both") and requested_device != f"cuda:{gpu['index']}":
                    continue
                if gpu["busy"] or gpu["free_mib"] < 16384 or gpu["util"] > 10:
                    continue
                reserve = (root.parent/f".reserve_{gpu['uuid']}").open("a")
                try:
                    fcntl.flock(reserve,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    reserve.close()
                    continue
                gpu_locks.append(reserve)
                selected.append(gpu)
                if len(gpu_locks) == gpu_count:
                    break
            if len(gpu_locks) < gpu_count:
                for reserve in gpu_locks:
                    reserve.close()
                gpu_locks.clear()
                time.sleep(60)
        # 使用GPU UUID，避免设备编号排序与其他进程环境不一致。
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in selected)
        os.environ["S4_CASE_DEVICES"] = ",".join(f"cuda:{index}" for index in range(gpu_count))
        device = "cuda:0"
        state.update(state="running", phase="allocation", gpus=selected,
                     case_devices=dict(zip(CASES,("cuda:0","cuda:1"))) if gpu_count==2 else dict.fromkeys(CASES,device))
        small.save_json(state_path,state)
        steps = (("smoke",smoke_run),("prepare",prepare),("qc",numerical_qc),("geometry",geometry_qc),
                 ("stage1",stage1),("stage2a",stage2a),("stage2b",stage2b))
        if validation_only:
            steps = steps[:3]
        for name, run in steps:
            if code_manifest() != launched["sources"]:
                raise RuntimeError("运行期间源码指纹发生变化")
            state["phase"] = name
            state["formal_inversion_started"] = any((root/"stage1"/case/"started.json").exists() for case in CASES)
            small.save_json(state_path,state)
            print(f"开始 S4 {name}",flush=True)
            outcome = run(root,device)
            if outcome is False:
                report(root)
                state.update(state="stopped_by_gate", phase=name)
                break
        else:
            if validation_only:
                state.update(state="completed",phase="qc")
            else:
                report(root)
                state.update(state="completed",phase="report")
    except Exception as error:
        state.update(state="failed",error=str(error))
        try:
            report(root)
        except Exception as report_error:
            state["report_error"] = str(report_error)
        raise
    finally:
        state["formal_inversion_started"] = any((root/"stage1"/case/"started.json").exists() for case in CASES)
        small.save_json(state_path,state)
        for reserve in gpu_locks:
            reserve.close()
        lock.close()


def submit(root, device, validation_only=False):
    """创建新任务目录并在独立会话启动本机监督器。"""
    root.mkdir(parents=True,exist_ok=False)
    version = subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    config = dict(run_id=root.name,submitted=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  git_head=version,sources=code_manifest(),python=sys.executable,torch=str(torch.__version__),
                  cuda=torch.version.cuda,seed=small.SEED,requested_device=device,validation_only=validation_only)
    small.save_json(root/"submission.json",config)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    with (root/"run.log").open("xb") as stream:
        task = subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"supervise","--root",str(root),"--device",device],
                                cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(json.dumps(dict(pid=task.pid,sid=os.getsid(task.pid),root=str(root),state="submitted")),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("submit","supervise","smoke","prepare","qc","geometry","stage1","stage2a","stage2b","report"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--device",default="auto",choices=("auto","both","cuda:0","cuda:1"))
    parser.add_argument("--validate-only",action="store_true",help="独立作业只运行 smoke、prepare 和 qc")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "submit":
        submit(root,args.device,args.validate_only)
    elif args.stage == "supervise":
        supervise(root,args.device)
    else:
        if args.device == "both":
            parser.error("双卡成对运行请使用 submit --device both")
        root.mkdir(parents=True,exist_ok=True)
        with (root/".supervisor.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device = "cuda:0" if args.device == "auto" else args.device
            actions = {"smoke":smoke_run,"prepare":prepare,"qc":numerical_qc,"geometry":geometry_qc,
                       "stage1":stage1,"stage2a":stage2a,"stage2b":stage2b}
            if args.stage == "report":
                report(root)
            else:
                if args.stage.startswith("stage"):
                    load_inputs(root)
                actions[args.stage](root,device)


if __name__ == "__main__":
    main()
