"""20 m Marmousi-2 高清 Stage 2：只读衔接 40 m 终模，独立体检、测速及归档。"""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import butter, sosfilt
import torch
import torch.distributed as dist

import run_sc_wsuot_marmousi as coarse
from run_sc_wsuot_ablation import LateWeightedL2, ScaledGrid, ScaledTV
from run_sc_wsuot_wide import validate_recipe

small = coarse.small
imaging = coarse.imaging
ROOT = imaging.DATA_ROOT / "sc_wsuot_marmousi_hd"
SOURCES = ("dip_ws_duot", "dip_l2", "initial")
BANDS = (3, 5, 8, 11)


def load_data(root):
    """输入归档目录；校验 SHA256，返回 SI 单位模型及 [炮,时间,道] 压力和配置。"""
    config = json.loads((root / "config.json").read_text())
    if small.sha256(root / "data.npz") != config["data_sha256"]:
        raise RuntimeError("HD 炮集指纹不符")
    with np.load(root / "data.npz") as archive:
        data = dict(archive)
    for filename, expected in config["coarse_inputs"].items():
        if small.sha256(Path(filename)) != expected:
            raise RuntimeError(f"只读 40 m 输入发生变化：{filename}")
    return data, config


def interpolate_velocity(velocity, z_old, x_old, z_new, x_new):
    """输入速度 m/s 和坐标 m；返回 [z_new,x_new] 双线性插值，禁止外推并保留原节点。"""
    interpolator = RegularGridInterpolator((z_old, x_old), velocity, method="linear", bounds_error=True)
    zz, xx = np.meshgrid(z_new, x_new, indexing="ij")
    points = np.column_stack((zz.ravel(), xx.ravel()))
    result = interpolator(points).reshape(len(z_new), len(x_new)).astype(np.float32)
    np.testing.assert_allclose(result[::2, ::2], velocity, rtol=0., atol=.001)
    return result


def prepare(root, device, smoke):
    """输入设备和模式；生成 20 m/1.5 ms 炮集及初模，输出频谱、PML 和插值诊断。"""
    if (root / "config.json").is_file():
        _, config = load_data(root)
        if config["smoke"] != smoke:
            raise RuntimeError("HD 归档模式不符")
        return
    old, old_config = coarse.load_data(coarse.ROOT)
    config = dict(nx=399, nz=151, dx_m=20., dz_m=20., nt=4000, dt_s=.0015,
                  x_start_m=5000., z_start_m=500., acquisition_z=4, nabc=240,
                  free_surface=False, vp_bound_m_s=[1400., 4800.], source_f0_hz=10.,
                  source_delay_s=.45, center_x_m=[7000., 11000.], smoke=smoke,
                  bandpass_order=16, lowpass_order=8, lr_start=8., lr_end=1.5,
                  schedule=list(zip(BANDS, (1, 1, 1, 1) if smoke else (30, 40, 50, 80))),
                  tv_alpha_x=.25, tv_alpha_z=.25, tv_initial_base_scale=.25,
                  tv_delta_m_s=imaging.TV_DELTA_M_S, tv_base_weight=imaging.TV_WEIGHT,
                  tv_target_deep_ratio=.05, tv_ratio_interval=[.03, .10])
    x = 5000. + 20. * np.arange(config["nx"])
    z = 500. + 20. * np.arange(config["nz"])
    np.testing.assert_array_equal(x[::2], old["x_m"])
    np.testing.assert_array_equal(z[::2], old["z_m"])
    native = coarse.load_marmousi_model(str(coarse.MODEL_DIR))
    sampled = coarse.resample_marmousi_model(x, z, native)
    truth = sampled["vp"].T.astype(np.float32)
    density = sampled["rho"].T.astype(np.float32)
    del native, sampled
    np.testing.assert_allclose(truth[::2, ::2], old["vp_true"], rtol=0., atol=.001)
    config["coarse_inputs"] = {}
    for path in (coarse.ROOT / "config.json", coarse.ROOT / "data.npz"):
        config["coarse_inputs"][str(path.resolve())] = small.sha256(path)
    data = dict(vp_true=truth, rho=density, x_m=x, z_m=z)
    for source in SOURCES:
        if source == "initial":
            velocity = old["vp_init"]
        else:
            path = coarse.ROOT / "stage1" / source / "final.npz"
            metrics_path = path.parent / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if metrics["updates"] != old_config["stage1_updates"]:
                raise RuntimeError(f"40 m 起点未完成：{source}")
            config["coarse_inputs"][str(path.resolve())] = small.sha256(path)
            config["coarse_inputs"][str(metrics_path.resolve())] = small.sha256(metrics_path)
            with np.load(path) as archive:
                velocity = archive["vp"]
        mapped = interpolate_velocity(velocity, old["z_m"], old["x_m"], z, x)
        data[f"vp_start_{source}"] = np.clip(mapped, *config["vp_bound_m_s"])
    path = coarse.ROOT / "stage2" / "final.npz"
    config["coarse_inputs"][str(path.resolve())] = small.sha256(path)
    with np.load(path) as archive:
        data["vp_40_stage2"] = interpolate_velocity(archive["vp"], old["z_m"], old["x_m"], z, x)
    data["vp_init"] = data["vp_start_initial"]
    source_x = old["source_x"] * 2
    receiver_x = np.arange(0, config["nx"], 2)
    if smoke:
        source_x = source_x[np.round(np.linspace(0, len(source_x) - 1, 6)).astype(int)]
        receiver_x = np.round(np.linspace(0, config["nx"] - 1, 64)).astype(int)
    offsets = np.abs(source_x[:, None] - receiver_x[None, :]) * config["dx_m"]
    data.update(source_x=source_x, receiver_x=receiver_x, offset_m=offsets,
                stage1_mask=offsets >= 1600.)
    dt = config["dt_s"]
    data["t"], raw_wavelet = small.wavelet(config["nt"], dt, 10., t0=.45)
    # 使用秒和 Hz 定义因果滤波；子波与压力应用同一算子，保留相位和时间起点。
    full_wavelet = sosfilt(butter(16, [1.5, 11.], fs=1 / dt, btype="bandpass", output="sos"), raw_wavelet)
    print(f"HD Vp={truth.min():.2f}–{truth.max():.2f} m/s，{len(source_x)} 炮 × {len(receiver_x)} 道", flush=True)
    full_pressure = coarse.predict(truth, data, config, full_wavelet, device)
    gain = 1. / small.rms(full_pressure)
    config["bands"] = {}
    for high in BANDS:
        if high == 11:
            wavelet, pressure = full_wavelet, full_pressure
        else:
            sos = butter(8, high, fs=1 / dt, btype="lowpass", output="sos")
            wavelet = sosfilt(sos, full_wavelet)
            pressure = sosfilt(sos, full_pressure, axis=1).astype(np.float32)
        replay = coarse.predict(truth, data, config, wavelet, device)
        error = small.rms(replay - pressure) / small.rms(pressure)
        power = np.abs(np.fft.rfft(wavelet, 32768)) ** 2
        frequency = np.fft.rfftfreq(32768, dt)
        f99 = float(frequency[np.searchsorted(np.cumsum(power), .99 * power.sum())])
        ppw_bound = config["vp_bound_m_s"][0] / (config["dx_m"] * f99)
        if error >= 1.e-4 or ppw_bound < 6.:
            raise RuntimeError(f"{high} Hz 回放/采样失败：{error}, {ppw_bound}")
        config["bands"][str(high)] = dict(replay_relative_error=error, f99_hz=f99,
                    source_peak_hz=float(frequency[power.argmax()]), bound_min_points_per_wavelength=ppw_bound,
                    truth_min_points_per_wavelength=float(truth.min()) / (config["dx_m"] * f99))
        data[f"p_{high}"] = pressure * gain
        data[f"wavelet_{high}"] = wavelet * gain
        print(f"{high} Hz：回放误差 {error:.3g}，f99={f99:.3f} Hz，下界 {ppw_bound:.2f} 点/波长", flush=True)
    # 小炮数实测表明 40/80 格的边界误差达 14–17%；保留原阻尼公式，增厚至 240 格。
    # 比较 320 格参考，既检查稳定性，也检查记录对吸收层厚度的收敛。
    uniform = np.full_like(truth, 4800.)
    pressure_configured = coarse.predict(uniform, data, config, data["wavelet_11"], device)
    thick_config = dict(config, nabc=320)
    pressure_reference = coarse.predict(uniform, data, thick_config, data["wavelet_11"], device)
    early = small.rms(pressure_configured[:, :config["nt"] // 2])
    tail = small.rms(pressure_configured[:, -100:])
    pml_difference = small.rms(pressure_configured - pressure_reference) / small.rms(pressure_reference)
    if tail / early >= .01 or pml_difference >= .01:
        raise RuntimeError(f"HD PML 检查失败：尾波比 {tail / early}, 加厚差异 {pml_difference}")
    old_pressure = old["p_5"].astype(np.float64)
    old_tail = float(np.sum(old_pressure[:, old["t"] >= 6.] ** 2) / np.sum(old_pressure ** 2))
    config.update(data_sha256=None, shots=len(source_x), receivers=len(receiver_x),
                  pressure_scale=gain, vp_true_range_m_s=[float(truth.min()), float(truth.max())],
                  last_sample_s=float(data["t"][-1]), old_pressure_energy_after_6_s=old_tail,
                  cfl_axial=4800. * dt / 20.,
                  pml_qc=dict(cells=240, reference_cells=320, physical_thickness_m=4800., tail_ratio=tail / early,
                              relative_to_reference=pml_difference, comparison_vp_m_s=4800.))
    print(f"HD PML 尾波比 {tail / early:.3g}，240/320 格差异 {pml_difference:.3g}", flush=True)
    small.save_npz(root / "data.npz", **data)
    config["data_sha256"] = small.sha256(root / "data.npz")
    small.save_json(root / "config.json", config)


def gradient_measurement(data, config, velocity, high, device, checkpoint_segments, indices=None):
    """输入 Vp m/s、频段 Hz、炮索引；返回晚时 L2 值、物理 Vp 梯度及照明（原始数值尺度）。"""
    if indices is None:
        indices = np.arange(len(data["source_x"]))
    local = coarse.shard_data(data, indices)
    model = ScaledGrid(velocity, data["rho"], config, coarse.parameter_scale(config), device)
    survey = imaging.make_survey(local, config, data[f"wavelet_{high}"])
    prop = coarse.make_fast_propagator(model, survey, device, config)
    gain = torch.as_tensor(1. + 3. * (data["t"] / data["t"][-1]) ** 1.5, device=device)
    loss_fn = LateWeightedL2(config["dt_s"], gain)
    prediction = prop.forward(checkpoint_segments=checkpoint_segments)
    observed = torch.as_tensor(data[f"p_{high}"][indices], device=device)
    loss = loss_fn.forward(prediction["p"], observed)
    loss.backward()
    result = (float(loss), model.vp.grad.detach().cpu().numpy().copy(),
              prediction["forward_wavefield_p"].cpu().numpy().copy())
    del model, prop, prediction, loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def tv_gradient(velocity, config, weight, device="cpu"):
    """输入 Vp m/s、无量纲权重；返回各向同性光滑 TV 标量及对物理 Vp 的梯度。"""
    velocity_tensor = torch.tensor(velocity, dtype=torch.float64, device=device, requires_grad=True)
    regularizer = ScaledTV(weight)
    regularizer.alphax = config["tv_alpha_x"]
    regularizer.alphaz = config["tv_alpha_z"]
    loss = regularizer(velocity_tensor)
    loss.backward()
    return float(loss), velocity_tensor.grad.cpu().numpy()


def gradient_ratios(data_gradient, regularization_gradient, config):
    """输入同单位的物理 Vp 梯度；去除左右各4%边缘后，输出浅中深 RMS 梯度比，无量纲。"""
    ratios = {}
    columns = slice(round(.04 * config["nx"]), round(.96 * config["nx"]))
    for label, rows in zip(("shallow", "middle", "deep"), np.array_split(np.arange(config["nz"]), 3)):
        numerator = small.rms(regularization_gradient[rows, columns])
        denominator = small.rms(data_gradient[rows, columns])
        ratios[label] = numerator / max(denominator, 1.e-30)
    return ratios


def fast_qc(root, device, checkpoint_segments):
    """输入 HD 归档与设备；输出三项方向导数、两源四频段梯度比和共同锁定的 TV 系数。"""
    data, config = load_data(root)
    output = root / "fast_qc"
    output.mkdir(exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved["data_sha256"] != config["data_sha256"]:
            raise RuntimeError("HD 体检指纹不符")
        if "config_sha256" in saved and saved["config_sha256"] != small.sha256(root / "config.json"):
            raise RuntimeError("HD 配置在体检后发生变化")
        return
    start = data["vp_start_dip_ws_duot"]
    loss, gradient, illumination = gradient_measurement(data, config, start, 11, device, checkpoint_segments)
    _, regularization_gradient = tv_gradient(data["vp_true"], config, 1.)
    gain = torch.as_tensor(1. + 3. * (data["t"] / data["t"][-1]) ** 1.5, device=device)
    loss_fn = LateWeightedL2(config["dt_s"], gain)
    observed = torch.as_tensor(data["p_11"], device=device)
    scale = coarse.parameter_scale(config)
    checks = {}
    for name in ("l2", "smooth_tv", "scaled_grid"):
        grad = regularization_gradient if name == "smooth_tv" else gradient
        if name == "scaled_grid":
            grad = grad * scale
        direction = np.zeros_like(grad)
        direction[round(.3 * config["nz"]):round(.9 * config["nz"]), 8:-8] = grad[round(.3 * config["nz"]):round(.9 * config["nz"]), 8:-8]
        direction /= max(float(np.abs(direction).max()), 1.e-30)
        physical_direction = direction * scale if name == "scaled_grid" else direction
        analytic = float(np.sum(grad * direction, dtype=np.float64))
        reference = data["vp_true"] if name == "smooth_tv" else start
        values = []
        step = 1.
        for sign in (-1., 1.):
            velocity = reference + sign * step * physical_direction
            if name == "smooth_tv":
                value, _ = tv_gradient(velocity, config, 1.)
            else:
                pressure = coarse.predict(velocity, data, config, data["wavelet_11"], device)
                value = float(loss_fn.forward(torch.as_tensor(pressure, device=device), observed))
            values.append(value)
        numerical = (values[1] - values[0]) / (2. * step)
        relative_error = abs(numerical - analytic) / max(abs(analytic), 1.e-30)
        checks[name] = dict(autodiff=analytic, finite_difference=numerical, relative_error=relative_error, step_m_s=step)
        print(f"HD 中心差分 {name}: {checks[name]}", flush=True)
    small.save_json(output / "finite_difference.json", checks)
    if any(item["relative_error"] >= .01 or not np.isfinite(item["relative_error"]) for item in checks.values()):
        raise RuntimeError("HD 中心差分误差超过 1%")
    # 像元数和波形幅度并不能单独决定 TV 梯度强度。只用共同的 WS 起点标定，随后两源共享。
    weights, ratios = {}, {}
    gradients = {}
    for high in BANDS:
        _, data_gradient, _ = gradient_measurement(data, config, start, high, device, checkpoint_segments)
        _, unit_tv_gradient = tv_gradient(start, config, 1.)
        energy_scale = (small.rms(data[f"p_{high}"]) / small.rms(data["p_11"])) ** 2
        proposed = config["tv_initial_base_scale"] * energy_scale
        before = gradient_ratios(data_gradient, proposed * unit_tv_gradient, config)
        multiplier = config["tv_target_deep_ratio"] / max(before["deep"], 1.e-30)
        weight = proposed * multiplier
        weights[str(high)] = dict(energy_scale=energy_scale, initial_weight=proposed,
                                  calibration_multiplier=multiplier, final_weight=weight)
        ratios[f"dip_ws_duot_{high}"] = gradient_ratios(data_gradient, weight * unit_tv_gradient, config)
        _, other_data_gradient, _ = gradient_measurement(data, config, data["vp_start_dip_l2"], high, device, checkpoint_segments)
        _, other_tv_gradient = tv_gradient(data["vp_start_dip_l2"], config, weight)
        ratios[f"dip_l2_{high}"] = gradient_ratios(other_data_gradient, other_tv_gradient, config)
        gradients[f"data_gradient_{high}"] = data_gradient
        gradients[f"tv_gradient_{high}"] = weight * unit_tv_gradient
        print(f"HD {high} Hz TV 权重 {weight:.6g}，主方法梯度比 {ratios[f'dip_ws_duot_{high}']}，对照 {ratios[f'dip_l2_{high}']}", flush=True)
    small.save_npz(output / "gradients.npz", **gradients)
    small.save_json(summary_path, dict(data_sha256=config["data_sha256"], config_sha256=small.sha256(root / "config.json"), finite_difference=checks,
                    tv_weights=weights, gradient_ratios=ratios,
                    calibration_source="dip_ws_duot; shared frozen coefficients for all starts",
                    tv_ratio_definition="RMS physical Vp TV gradient / RMS physical Vp data gradient before preconditioning"))


def check_ddp(root, device, checkpoint_segments):
    """输入双卡分炮配置；比较全炮与分炮求和的物理梯度、照明和一次 Adam 更新，无量纲误差。"""
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError("--check-ddp 请用两进程 torchrun")
    data, config = load_data(root)
    rank = dist.get_rank()
    velocity = data["vp_start_dip_ws_duot"]
    if rank == 0:
        _, full_gradient, full_illumination = gradient_measurement(data, config, velocity, 11, device, checkpoint_segments)
    indices = coarse.shot_shard(len(data["source_x"]), rank, 2)
    _, local_gradient, local_illumination = gradient_measurement(data, config, velocity, 11, device, checkpoint_segments, indices)
    gradient_tensor = torch.as_tensor(local_gradient, device=device)
    illumination_tensor = torch.as_tensor(local_illumination, device=device)
    dist.all_reduce(gradient_tensor)
    dist.all_reduce(illumination_tensor)
    if rank == 0:
        gradient_sum = gradient_tensor.cpu().numpy()
        illumination_sum = illumination_tensor.cpu().numpy()
        error = np.linalg.norm(gradient_sum - full_gradient) / np.linalg.norm(full_gradient)
        illumination_error = np.linalg.norm(illumination_sum - full_illumination) / np.linalg.norm(full_illumination)
        print(f"HD 双卡原始梯度误差 {error:.3g}，照明误差 {illumination_error:.3g}", flush=True)
        qc = json.loads((root / "fast_qc/summary.json").read_text())
        _, tv_grad = tv_gradient(velocity, config, qc["tv_weights"]["11"]["final_weight"])
        updates = []
        for gradient, illumination in ((full_gradient, full_illumination), (gradient_sum, illumination_sum)):
            model = ScaledGrid(velocity, data["rho"], config, coarse.parameter_scale(config), device)
            optimizer = torch.optim.Adam(model.parameters(), lr=8.)
            optimizer.register_step_post_hook(model.after_update)
            processor = imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=True)
            processed = processor.forward(config["nx"], config["nz"], float(velocity.max()), (gradient + tv_grad).astype(np.float32), illumination)
            # 与 AcousticFWI.process_gradient 一致：NumPy 照明预处理后恢复传播器浮点类型。
            model.vp.grad = torch.as_tensor(processed, dtype=model.vp.dtype, device=device)
            model.u.grad = model.scale * model.vp.grad
            optimizer.step()
            model.forward()
            updates.append(model.get_model("vp") - velocity)
        update_error = np.linalg.norm(updates[1] - updates[0]) / max(np.linalg.norm(updates[0]), 1.e-30)
        result = dict(data_sha256=config["data_sha256"], raw_gradient_relative_l2=float(error),
                      illumination_relative_l2=float(illumination_error), adam_update_relative_l2=float(update_error),
                      passed=bool(error < 1.e-5 and illumination_error < 1.e-5 and update_error < 1.e-5))
        small.save_json(root / "fast_qc/ddp.json", result)
        print(f"HD 单/双卡一致性 {result}", flush=True)
        if not result["passed"]:
            raise RuntimeError("HD 单/双卡一致性超过 1e-5")
    coarse.dist_barrier()


def make_fwi(data, config, qc, velocity, source, high, total, device):
    """输入 SI 单位模型与累计步号；返回固定 TV/晚时权重、全局余弦学习率的 FWI 和优化器。"""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    indices = coarse.shot_shard(len(data["source_x"]), rank, world_size)
    local = coarse.shard_data(data, indices)
    model = ScaledGrid(velocity, data["rho"], config, coarse.parameter_scale(config), device)
    coarse.broadcast_model_state(model)
    survey = imaging.make_survey(local, config, data[f"wavelet_{high}"])
    observation = imaging.SeismicData(survey)
    observation.data = {"p": data[f"p_{high}"][indices]}
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr_start"])
    optimizer.register_step_post_hook(model.after_update)
    budget = sum(count for _, count in config["schedule"])

    def lr_multiplier(step):
        """输入当前频段步号；输出无量纲倍率，使所有频段沿同一余弦轨迹退火。"""
        rate = config["lr_end"] + .5 * (config["lr_start"] - config["lr_end"]) * (1. + math.cos(math.pi * (total + step) / budget))
        return rate / config["lr_start"]

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    gain = torch.as_tensor(1. + 3. * (data["t"] / data["t"][-1]) ** 1.5, device=device)
    regularizer = ScaledTV(qc["tv_weights"][str(high)]["final_weight"] / world_size)
    fwi = coarse.DistributedScaledFWI(propagator=coarse.make_fast_propagator(model, survey, device, config),
                model=model, optimizer=optimizer, scheduler=scheduler, loss_fn=LateWeightedL2(config["dt_s"], gain),
                obs_data=observation, gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=True),
                regularization_fn=regularizer, regularization_weights_x=[.25, 0.], regularization_weights_z=[.25, 0.],
                waveform_normalize=False, cache_result=True, cache_result_epoch=1)
    return fwi, optimizer, scheduler


def run(root, source, device, checkpoint_segments):
    """输入冻结起点和重算段数；按四频段优化 Vp，输出每5轮检查点、逐段指标及最终炮集。"""
    data, config = load_data(root)
    qc = json.loads((root / "fast_qc/summary.json").read_text())
    if qc["data_sha256"] != config["data_sha256"]:
        raise RuntimeError("HD 体检与炮集不符")
    if "config_sha256" in qc and qc["config_sha256"] != small.sha256(root / "config.json"):
        raise RuntimeError("HD 配置在体检后发生变化")
    if any(not np.isfinite(check["relative_error"]) or check["relative_error"] >= .01
           for check in qc["finite_difference"].values()):
        raise RuntimeError("HD 方向导数未通过 1% 门槛")
    low_ratio, high_ratio = config["tv_ratio_interval"]
    if any(not low_ratio <= values["deep"] <= high_ratio for values in qc["gradient_ratios"].values()):
        raise RuntimeError("两组起点的深部 TV/数据梯度比未同时落入冻结区间")
    rank = dist.get_rank() if dist.is_initialized() else 0
    output = root / "runs" / source
    velocity = data[f"vp_start_{source}"]
    recipe = dict(source=source, data_sha256=config["data_sha256"], coarse_inputs=config["coarse_inputs"],
                  initial_vp_sha256=hashlib.sha256(velocity.tobytes()).hexdigest(), schedule=config["schedule"],
                  lr_start=config["lr_start"], lr_end=config["lr_end"], checkpoint_segments=checkpoint_segments,
                  tv_weights=qc["tv_weights"], tv_alpha_x=.25, tv_alpha_z=.25,
                  depth_scale=coarse.parameter_scale(config).ravel().tolist(),
                  late_gain="1+3*(t/t_end)**1.5", scheduler="global cosine; fresh Adam per band",
                  driver_sha256=small.sha256(Path(__file__)), nabc=config["nabc"],
                  config_sha256=small.sha256(root / "config.json"),
                  qc_sha256=small.sha256(root / "fast_qc/summary.json"))
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        validate_recipe(output / "recipe.json", recipe)
    coarse.dist_barrier()
    if (output / "metrics.json").is_file():
        return
    total, seconds = 0, 0.
    for high, count in config["schedule"]:
        band = output / f"band_{high}"
        if rank == 0:
            band.mkdir(exist_ok=True)
        coarse.dist_barrier()
        fwi, optimizer, scheduler = make_fwi(data, config, qc, velocity, source, high, total, device)
        velocity, losses, elapsed = coarse.distributed_iterate(fwi, optimizer, scheduler, band, count, total, device, checkpoint_segments)
        total += len(losses)
        seconds += elapsed
        if rank == 0:
            metrics = coarse.model_metrics(velocity, data, config)
            metrics.update(updates=len(losses), global_update=total, native_loss_increases=int((np.diff(losses) > 0).sum()))
            small.save_json(band / "metrics.json", metrics)
        del fwi, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        coarse.dist_barrier()
    pressure = coarse.predict(velocity, data, config, data["wavelet_11"], device)
    if rank == 0:
        metrics = coarse.model_metrics(velocity, data, config)
        metrics.update(updates=total, wall_seconds=seconds, source=source,
                       pressure_relative_rms=small.rms(pressure - data["p_11"]) / small.rms(data["p_11"]))
        small.save_npz(output / "final.npz", vp=velocity, p_syn=pressure)
        small.save_json(output / "metrics.json", metrics)
        print(f"HD {source} 完成：中心 RMSE {metrics['center']['rmse_m_s']:.2f} m/s，压力相对 RMS {metrics['pressure_relative_rms']:.5f}", flush=True)
    coarse.dist_barrier()


def bench_worker(root, source, device, checkpoint_segments, repeats):
    """输入实际炮集和设备；1次热身后测完整迭代，输出秒/轮和每卡峰值显存字节。"""
    data, config = load_data(root)
    qc = json.loads((root / "fast_qc/summary.json").read_text())
    fwi, optimizer, scheduler = make_fwi(data, config, qc, data[f"vp_start_{source}"], source, 11, 0, device)
    durations = []
    peak = 0
    for index in range(repeats + 1):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        fwi.forward(iteration=1, start_iter=index, batch_size=fwi.propagator.src_n, checkpoint_segments=checkpoint_segments)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - begin
        peak = max(peak, torch.cuda.max_memory_allocated(device))
        if index:
            durations.append(elapsed)
        for field in ("iter_vp", "iter_rho", "iter_loss", "cache_iter_index", "iter_vp_grad"):
            getattr(fwi, field).clear()
        print(f"bench ckpt={checkpoint_segments} step={index} {elapsed:.2f} s", flush=True)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if world_size > 1:
        measurement = torch.tensor([np.median(durations), peak], dtype=torch.float64, device=device)
        dist.all_reduce(measurement, op=dist.ReduceOp.MAX)
        elapsed, peak = measurement.cpu().numpy()
    else:
        elapsed = float(np.median(durations))
    if rank == 0:
        output = root / "bench"
        output.mkdir(exist_ok=True)
        small.save_json(output / f"{world_size}gpu_ckpt{checkpoint_segments}.json",
                        dict(seconds_per_iteration=float(elapsed), peak_allocated_bytes=int(peak), world_size=world_size,
                             checkpoint_segments=checkpoint_segments, warmup=1, measured_steps=repeats,
                             data_sha256=config["data_sha256"]))


def bench(root, source, device, smoke, check_ddp, repeats):
    """输入候选重算档位；独立子进程实测，避免 OOM 后污染后续测量，输出可复核推荐。"""
    output = root / "bench"
    output.mkdir(exist_ok=True)
    results = []
    # 240 格边界下，未重算波场的理论单场存储已超过 300 GB，不试跑会明显超显存的档位。
    modes = [(1, 8), (1, 12), (1, 16)]
    if check_ddp:
        modes += [(2, 4), (2, 8)]
    for world_size, segments in modes:
        filename = output / f"{world_size}gpu_ckpt{segments}.json"
        if not filename.is_file():
            command = [sys.executable]
            if world_size > 1:
                command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
            command += [str(Path(__file__).resolve()), "bench", "--bench-worker", "--out", str(root),
                        "--source", source, "--device", device, "--checkpoint-segments", str(segments),
                        "--bench-repeats", str(repeats)]
            if smoke:
                command.append("--smoke")
            log = output / f"{world_size}gpu_ckpt{segments}.log"
            print(f"测速 {world_size} GPU，ckpt={segments}；日志 {log}", flush=True)
            with log.open("w") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode:
                results.append(dict(world_size=world_size, checkpoint_segments=segments, failed_exit_code=completed.returncode))
                continue
        results.append(json.loads(filename.read_text()))
        print(f"测速结果 {results[-1]}", flush=True)
    singles = [result for result in results if result.get("world_size") == 1 and "seconds_per_iteration" in result]
    if not singles:
        raise RuntimeError("没有可用的单卡测速配置")
    best = min(singles, key=lambda result: result["seconds_per_iteration"])
    small.save_json(output / "summary.json", dict(results=results, recommended_mode_a=best))
    print(f"模式 A 推荐 --checkpoint-segments {best['checkpoint_segments']}；预计单组 {best['seconds_per_iteration'] * (4 if smoke else 200) / 60:.1f} 分钟（不含归档与评估）", flush=True)


def spectrum_metrics(velocity, truth, x, z):
    """输入 Vp m/s 和坐标 m；输出深部 2–4 周/km 空间波数窗的能量比、相干度及复谱误差。"""
    mask_z = (z >= 2000.) & (z <= 3500.)
    mask_x = (x >= 6000.) & (x <= 12000.)
    reference = truth[np.ix_(mask_z, mask_x)].astype(np.float64)
    estimate = velocity[np.ix_(mask_z, mask_x)].astype(np.float64)
    window = np.hanning(reference.shape[0])[:, None] * np.hanning(reference.shape[1])[None, :]
    ref_spectrum = np.fft.rfft2((reference - reference.mean()) * window)
    est_spectrum = np.fft.rfft2((estimate - estimate.mean()) * window)
    kz = np.fft.fftfreq(reference.shape[0], float(z[1] - z[0]))[:, None]
    kx = np.fft.rfftfreq(reference.shape[1], float(x[1] - x[0]))[None, :]
    radial = np.sqrt(kz ** 2 + kx ** 2)
    mask = (radial >= .002) & (radial <= .004)
    ref = ref_spectrum[mask]
    est = est_spectrum[mask]
    ref_energy = float(np.sum(np.abs(ref) ** 2))
    est_energy = float(np.sum(np.abs(est) ** 2))
    coherence = abs(np.vdot(ref, est)) / max(np.sqrt(ref_energy * est_energy), 1.e-30)
    return dict(radial_band_cycles_per_km=[2., 4.], energy_ratio=est_energy / max(ref_energy, 1.e-30),
                spectral_coherence=float(coherence), relative_complex_spectral_error=float(np.linalg.norm(est - ref) / max(np.linalg.norm(ref), 1.e-30)),
                note="Hann window; 250–500 m spatial wavelengths; energy alone is not recovery accuracy")


def report(root):
    """输入已完成归档；输出统一20m真值口径指标、速度/误差图、深部放大及各源历史。"""
    data, config = load_data(root)
    plt = small.plt
    truth = data["vp_true"]
    cases = [("True 20m", truth), ("40m Stage1 WS interpolated", data["vp_start_dip_ws_duot"]),
             ("40m Stage2 interpolated", data["vp_40_stage2"])]
    summary = dict(config=config, runs={}, references={})
    for label, velocity in cases:
        summary["references"][label] = coarse.model_metrics(velocity, data, config)
        summary["references"][label]["deep_high_wavenumber"] = spectrum_metrics(velocity, truth, data["x_m"], data["z_m"])
    lines = ["# Marmousi-2 HD · 20 m · 1.5–11 Hz", "",
             "Velocity metrics use the native 20 m truth. The 40 m interpolated references are not equal-band/equal-budget competitors.", "",
             "| Source | Region | RMSE (m/s) | Relative L2 | SSIM | SNR (dB) | Shallow RMSE | Middle RMSE | Deep RMSE | Pressure relative RMS |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for source in ("dip_l2", "dip_ws_duot", "initial"):
        output = root / "runs" / source
        if not (output / "metrics.json").is_file():
            continue
        metrics = json.loads((output / "metrics.json").read_text())
        with np.load(output / "final.npz") as archive:
            velocity = archive["vp"]
            pressure = archive["p_syn"]
        metrics["deep_high_wavenumber"] = spectrum_metrics(velocity, truth, data["x_m"], data["z_m"])
        metrics["pressure_by_time"] = {}
        for lo, hi in ((0., 3.), (3., 5.), (5., 6.)):
            mask = (data["t"] >= lo) & (data["t"] < hi)
            metrics["pressure_by_time"][f"{lo:g}_{hi:g}_s"] = small.rms(pressure[:, mask] - data["p_11"][:, mask]) / small.rms(data["p_11"][:, mask])
        summary["runs"][source] = metrics
        cases.append((f"HD from {source}", velocity))
        for region in ("full", "center"):
            values = metrics[region]
            pressure_text = f"{metrics['pressure_relative_rms']:.6f}" if region == "full" else "—"
            lines.append(f"| {source} | {region} | {values['rmse_m_s']:.2f} | {values['relative_l2']:.6f} | {values['ssim']:.5f} | {values['snr_db']:.3f} | {values['shallow_rmse_m_s']:.2f} | {values['middle_rmse_m_s']:.2f} | {values['deep_rmse_m_s']:.2f} | {pressure_text} |")
    lines += ["", "Deep spatial spectrum: 2–4 cycles/km (250–500 m); energy ratio must be read together with coherence and complex spectral error.", "",
              "| Source | Energy ratio | Spectral coherence | Relative complex spectral error |", "|---|---:|---:|---:|"]
    for source, metrics in summary["runs"].items():
        spectrum = metrics["deep_high_wavenumber"]
        lines.append(f"| {source} | {spectrum['energy_ratio']:.5f} | {spectrum['spectral_coherence']:.5f} | {spectrum['relative_complex_spectral_error']:.5f} |")
    (root / "metrics_table.md").write_text("\n".join(lines) + "\n")
    small.save_json(root / "summary.json", summary)
    x, z = data["x_m"], data["z_m"]
    for filename, zoom in (("velocity_comparison.png", False), ("deep_zoom_comparison.png", True)):
        rows = (z >= 2000.) & (z <= 3500.) if zoom else np.ones(len(z), dtype=bool)
        columns = (x >= 6000.) & (x <= 12000.) if zoom else np.ones(len(x), dtype=bool)
        region = np.ix_(rows, columns)
        extent = (x[columns][0] - 10., x[columns][-1] + 10., z[rows][-1] + 10., z[rows][0] - 10.)
        fig, axes = plt.subplots(2, len(cases), figsize=(3.4 * len(cases), 5.4), layout="constrained")
        limit = max(float(np.abs(velocity - truth).max()) for _, velocity in cases)
        for index, (label, velocity) in enumerate(cases):
            image_vp = axes[0, index].imshow(velocity[region], extent=extent, vmin=1400., vmax=4800., aspect="auto", cmap="viridis")
            image_error = axes[1, index].imshow((velocity - truth)[region], extent=extent, vmin=-limit, vmax=limit, aspect="auto", cmap="RdBu_r")
            axes[0, index].set_title(label)
            axes[1, index].set_xlabel("Distance (m)")
        axes[0, 0].set_ylabel("Depth (m)")
        axes[1, 0].set_ylabel("Depth (m)")
        fig.colorbar(image_vp, ax=axes[0].tolist(), label="Vp (m/s)")
        fig.colorbar(image_error, ax=axes[1].tolist(), label="Vp residual (m/s)")
        fig.savefig(root / filename, dpi=180)
        plt.close(fig)
    center = (x >= 7000.) & (x < 11000.)
    fig, axis = plt.subplots(figsize=(6., 6.), layout="constrained")
    for label, velocity in cases:
        axis.plot(np.median(velocity[:, center], axis=1), z, label=label)
    axis.invert_yaxis()
    axis.set(xlabel="Center median Vp (m/s)", ylabel="Depth (m)")
    axis.legend(fontsize=8)
    fig.savefig(root / "center_profiles.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12., 4.), layout="constrained")
    depth_rows = np.array_split(np.arange(config["nz"]), 3)
    for source in SOURCES:
        for high, _ in config["schedule"]:
            history = root / "runs" / source / f"band_{high}" / "history.npz"
            if not history.is_file():
                continue
            with np.load(history) as archive:
                error = archive["vp_m_s"][:, :, center] - truth[:, center]
                updates = archive["update"]
            for axis, selected in zip(axes, depth_rows):
                axis.plot(updates, np.sqrt(np.mean(error[:, selected] ** 2, axis=(1, 2))), color=f"C{SOURCES.index(source)}", label=source if high == BANDS[0] else None)
    for axis, selected in zip(axes, depth_rows):
        axis.set(xlabel="HD update", ylabel="Center Vp RMSE (m/s)", title=f"{z[selected[0]]:.0f}–{z[selected[-1]]:.0f} m")
    handles, _ = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend()
    fig.savefig(root / "depth_rmse_history.png", dpi=180)
    plt.close(fig)
    # 完成标志来自数值文件及历史，不以绘图存在或进度条结束代替迭代数核验。
    qc = json.loads((root / "fast_qc/summary.json").read_text())
    histories = {}
    recipes = {}
    for source in summary["runs"]:
        recipe = json.loads((root / "runs" / source / "recipe.json").read_text())
        recipes[source] = dict(data_matches=recipe["data_sha256"] == config["data_sha256"],
                              config_matches=recipe["config_sha256"] == small.sha256(root / "config.json"),
                              driver_matches=recipe["driver_sha256"] == small.sha256(Path(__file__)),
                              qc_matches=recipe["qc_sha256"] == small.sha256(root / "fast_qc/summary.json"))
        for high, count in config["schedule"]:
            history = root / "runs" / source / f"band_{high}" / "history.npz"
            with np.load(history) as archive:
                velocities = archive["vp_m_s"]
                losses = archive["loss_before_update"]
                histories[f"{source}/band_{high}"] = dict(expected=count, completed=len(losses),
                    finite=bool(np.isfinite(velocities).all() and np.isfinite(losses).all()),
                    in_bounds=bool(velocities.min() >= 1400. - .001 and velocities.max() <= 4800. + .001))
    frozen_changes = []
    manifest_path = ROOT / "logs/frozen_manifest.json"
    if manifest_path.is_file():
        for filename, expected in json.loads(manifest_path.read_text()).items():
            if small.sha256(Path(filename)) != expected:
                frozen_changes.append(filename)
    gates = dict(mode_a_complete=all(source in summary["runs"] for source in ("dip_l2", "dip_ws_duot")),
                 histories_complete=bool(histories) and all(item["completed"] == item["expected"] for item in histories.values()),
                 histories_finite_and_bounded=bool(histories) and all(item["finite"] and item["in_bounds"] for item in histories.values()),
                 recipes_consistent=bool(recipes) and all(all(item.values()) for item in recipes.values()),
                 finite_difference_under_one_percent=all(item["relative_error"] < .01 for item in qc["finite_difference"].values()),
                 deep_tv_ratio_in_range=all(.03 <= item["deep"] <= .10 for item in qc["gradient_ratios"].values()),
                 replay_under_1e_4=all(item["replay_relative_error"] < 1.e-4 for item in config["bands"].values()),
                 bound_ppw_at_least_six=all(item["bound_min_points_per_wavelength"] >= 6. for item in config["bands"].values()),
                 pml_convergence=bool(config["pml_qc"]["relative_to_reference"] < .01 and config["pml_qc"]["tail_ratio"] < .01),
                 original_files_unchanged=not frozen_changes)
    ddp_path = root / "fast_qc/ddp.json"
    if ddp_path.is_file():
        gates["ddp_consistent"] = json.loads(ddp_path.read_text())["passed"]
    validation = dict(gates=gates, history_checks=histories, recipe_checks=recipes,
                      frozen_manifest_checked=manifest_path.is_file(), frozen_changes=frozen_changes,
                      data_sha256=config["data_sha256"], driver_sha256=small.sha256(Path(__file__)))
    small.save_json(root / "validation.json", validation)
    print(f"HD 报告：{len(summary['runs'])} 组，校验 {gates}", flush=True)


def main():
    """解析五个科研阶段；锁定独立归档，支持单卡及 torchrun，异常时不在 finally 等待集体通信。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fast-qc", "bench", "run", "report"))
    parser.add_argument("--source", choices=SOURCES, default="dip_ws_duot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint-segments", type=int, default=8)
    parser.add_argument("--check-ddp", action="store_true")
    parser.add_argument("--bench-repeats", type=int, default=2)
    parser.add_argument("--bench-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = (args.out or (ROOT / "smoke" if args.smoke else ROOT)).resolve()
    if ROOT.resolve() != root and ROOT.resolve() not in root.parents:
        parser.error("HD 输出必须位于独立的 sc_wsuot_marmousi_hd 目录内")
    rank, world_size, device = coarse.init_distributed(args.device)
    lock_file = None
    try:
        if args.stage != "prepare":
            config = json.loads((root / "config.json").read_text())
            if config["smoke"] != args.smoke:
                raise RuntimeError("--smoke 与归档模式不符")
        if args.stage == "run":
            lock_dir = root / "runs" / args.source
        elif args.bench_worker:
            lock_dir = root / "bench" / f"worker_{world_size}_{args.checkpoint_segments}"
        else:
            lock_dir = root
        if rank == 0:
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_file = (lock_dir / ".run.lock").open("a")
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        coarse.dist_barrier()
        if args.stage == "prepare":
            if world_size != 1:
                raise RuntimeError("prepare 使用单卡")
            prepare(root, device, args.smoke)
        elif args.stage == "fast-qc":
            if rank == 0:
                fast_qc(root, device, args.checkpoint_segments)
            coarse.dist_barrier()
            if args.check_ddp:
                check_ddp(root, device, args.checkpoint_segments)
        elif args.stage == "bench":
            if args.bench_worker:
                bench_worker(root, args.source, device, args.checkpoint_segments, args.bench_repeats)
            elif world_size == 1:
                bench(root, args.source, device, args.smoke, args.check_ddp, args.bench_repeats)
            else:
                raise RuntimeError("bench 主入口使用单进程；需要双卡测速可加 --check-ddp")
        elif args.stage == "run":
            run(root, args.source, device, args.checkpoint_segments)
        elif rank == 0:
            report(root)
        coarse.dist_barrier()
    finally:
        if lock_file is not None:
            lock_file.close()
        coarse.cleanup_distributed()


if __name__ == "__main__":
    main()
