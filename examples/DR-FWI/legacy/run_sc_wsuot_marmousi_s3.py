"""S3：冻结频段入口上的TV/照明五组50轮专项验证；不启动完整多频段反演。"""

import argparse
import copy
import fcntl
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import sc_wsuot_s3_utils as s3
from run_sc_wsuot_ablation import ScaledGrid, LateWeightedL2
from run_sc_wsuot_wide import validate_recipe

inc, small, coarse, imaging = s3.inc, s3.small, s3.coarse, s3.imaging
POLICIES = {
    "A": (False, False, False),
    "B": (True, False, False),
    "C": (False, True, False),
    "D": (False, False, True),
    "E": (False, True, True),
}


def tv_with_gradient(velocity, config, coefficient, weights):
    """输入Vp(m/s)与固定空间权重；输出保持原TV形式的标量及对Vp的完整梯度。"""
    tensor = torch.tensor(velocity, dtype=torch.float32, requires_grad=True)
    regularizer = inc.DepthTaperTV(config, coefficient, spatial_weights=weights)
    value = regularizer(tensor)
    value.backward()
    return float(value.detach()), tensor.grad.numpy().copy()


def calibrate(smoke, device, segments):
    """输入模式；在共同11Hz频段入口按局部数据/TV梯度定权，平滑后冻结，不读取真值误差。"""
    gate = inc.read_json(s3.ROOT / "tv_imbalance_gate.json")
    if not gate["passed"]:
        raise RuntimeError("尚未确认局部TV标定失衡")
    folder = s3.ROOT / "calibration" / ("smoke" if smoke else "formal")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").is_file():
        return
    data, config, qc = s3.load_case(smoke)
    velocity, _, _ = s3.snapshot("band8_end", data)
    coefficient = qc["tv_weights"]["11"]["final_weight"]
    raw = s3.raw_gradients(velocity, data, config, 11, coefficient, device, segments)
    weights = np.ones((config["nz"] - 1, config["nx"] - 1), dtype=np.float32)
    x, z = data["x_m"], data["z_m"]
    cell_x = 0.5 * (x[:-1] + x[1:])
    cell_z = 0.5 * (z[:-1] + z[1:])
    target = config["tv_target_deep_ratio"]
    iterations = []
    for iteration in range(3):
        _, tv_grad = tv_with_gradient(velocity, config, coefficient, weights)
        correction = np.ones_like(weights)
        for zlo in np.arange(500.0, 3500.0, 400.0):
            for xlo in np.arange(5000.0, 12961.0, 1000.0):
                nodes = np.ix_((z >= zlo) & (z < zlo + 400), (x >= xlo) & (x < xlo + 1000))
                cells = np.ix_(
                    (cell_z >= zlo) & (cell_z < zlo + 400), (cell_x >= xlo) & (cell_x < xlo + 1000)
                )
                ratio = float(
                    np.linalg.norm(tv_grad[nodes])
                    / max(np.linalg.norm(raw["data_gradient"][nodes]), 1.0e-30)
                )
                correction[cells] = min(1.0, target / max(ratio, 1.0e-30))
        weights = gaussian_filter(
            weights * correction, sigma=(200.0 / 20.0, 400.0 / 20.0), mode="nearest"
        )
        weights = np.clip(weights, 0.05, 1.0).astype(np.float32)
        _, actual = tv_with_gradient(velocity, config, coefficient, weights)
        iterations.append(
            dict(
                iteration=iteration + 1,
                weight_range=[float(weights.min()), float(weights.max())],
                actual_deep_ratios=inc.ratios(raw["data_gradient"], actual, data),
            )
        )
    _, after = tv_with_gradient(velocity, config, coefficient, weights)
    fields = dict(raw)
    fields["tv_gradient"] = after
    fields["total_gradient"] = raw["data_gradient"] + after
    records = s3.regional_statistics(velocity, fields, data)
    s3.save_table(folder / "adaptive_actual_ratios", records)
    small.save_npz(
        folder / "weights.npz",
        spatial_weights=weights,
        data_gradient=raw["data_gradient"],
        original_tv_gradient=raw["tv_gradient"],
        adaptive_tv_gradient=after,
        reference_vp=velocity,
    )
    summary = dict(
        smoke=smoke,
        band_hz=11,
        coefficient=coefficient,
        global_calibration_unchanged=True,
        target_local_ratio=target,
        cell_weights_bounds=[0.05, 1.0],
        smoothing_sigma_m=[200.0, 400.0],
        iterations=iterations,
        frozen_for_entire_band=True,
        uses_truth_error=False,
        data_sha256=small.sha256(inc.ROOT / "data.npz"),
        weights_sha256=small.sha256(folder / "weights.npz"),
        caveat="Local gradient ratios are remeasured; smoothing and nonzero weight floor prevent an exact per-cell target.",
    )
    small.save_json(folder / "summary.json", summary)
    print(summary, flush=True)


class DiagnosticFWI(coarse.DistributedScaledFWI):
    """原生FWI的只读梯度记录钩子；不更改原数据损失、传播器或优化器更新。"""

    def process_gradient(self, parameter, forw, idx=None):
        """输入总物理梯度；保存TV分解及原生预条件输出，便于核对实际Vp更新。"""
        if idx == 0:
            before = self.model.vp.detach().cpu().numpy().copy()
            total = parameter.grad.detach().cpu().numpy().copy()
            _, tv_grad = tv_with_gradient(
                before, self.s3_config, self.s3_coefficient, self.s3_weights
            )
            self.s3_last = dict(
                velocity_before=before,
                total_gradient=total,
                tv_gradient=tv_grad,
                data_gradient=total - tv_grad,
                illumination=np.array(forw, copy=True),
                parameter_scale=self.model.scale.detach().cpu().numpy().copy(),
            )
        super().process_gradient(parameter, forw, idx)
        if idx == 0:
            self.s3_last["processed_total_gradient"] = parameter.grad.detach().cpu().numpy().copy()
            self.s3_last["parameter_gradient_processed"] = (
                self.model.u.grad.detach().cpu().numpy().copy()
            )

    def record_update(self, optimizer, args, kwargs):
        """输入Adam更新后的状态；保存真实Vp变化(m/s)、分层误差和每5轮完整诊断。"""
        self.s3_count += 1
        arrays = self.s3_last
        after = (
            (self.model.vp_start + self.model.scale * self.model.u).detach().cpu().numpy().copy()
        )
        delta = after - arrays["velocity_before"]
        arrays.update(velocity_after=after, delta_v_total=delta)
        center = (self.s3_data["x_m"] >= 7000.0) & (self.s3_data["x_m"] < 11000.0)
        bottom = self.s3_data["z_m"] >= 3000.0
        error = after - self.s3_data["vp_true"]
        row = dict(
            update=self.s3_count,
            center_rmse_m_s=small.rms(error[:, center]),
            bottom500_center_rmse_m_s=small.rms(error[np.ix_(bottom, center)]),
            bottom500_center_bias_m_s=float(error[np.ix_(bottom, center)].mean()),
            actual_update_rms_m_s=small.rms(delta),
            raw_gradient_dot_actual_update=float(
                np.sum(arrays["total_gradient"].astype("float64") * delta)
            ),
            learning_rate=float(optimizer.param_groups[0]["lr"]),
        )
        self.s3_rows.append(row)
        if self.s3_count == 1 or self.s3_count % 5 == 0 or self.s3_smoke:
            multiplier = s3.illumination_multiplier(
                arrays["illumination"], self.s3_config, self.s3_bounded
            )
            arrays["illumination_multiplier"] = multiplier
            arrays["processed_data_gradient"] = arrays["data_gradient"] * multiplier
            arrays["processed_tv_gradient"] = arrays["tv_gradient"] * multiplier
            arrays["parameter_gradient_raw"] = (
                arrays["total_gradient"] * self.model.scale.detach().cpu().numpy()
            )
            row["processed_decomposition_relative_error"] = s3.relative_error(
                arrays["processed_data_gradient"] + arrays["processed_tv_gradient"],
                arrays["processed_total_gradient"],
            )
            if row["processed_decomposition_relative_error"] >= 1.0e-5:
                raise RuntimeError("预条件梯度分解不一致")
            folder = self.s3_output / "diagnostics"
            folder.mkdir(exist_ok=True)
            small.save_npz(folder / f"update_{self.s3_count:03d}.npz", **arrays)
            torch.save(optimizer.state_dict(), folder / f"optimizer_{self.s3_count:03d}.pt")
            small.save_json(self.s3_output / "update_statistics.json", self.s3_rows)
        if self.s3_case == "A" and not self.s3_smoke:
            with np.load(inc.ROOT / "runs/dip_ws_duot/band_11/history.npz") as reference:
                expected = reference["vp_m_s"][self.s3_count - 1]
            difference = float(abs(after - expected).max())
            row["frozen_A_max_velocity_difference_m_s"] = difference
            if difference > 0.01:
                raise RuntimeError(f"A未复现原生同起点更新：{difference}m/s")


def make_fwi(
    velocity,
    data,
    config,
    qc,
    device,
    case,
    disable_tv=False,
    adaptive_tv=False,
    bounded=False,
    weights=None,
):
    """输入共同频段起点；返回与原11Hz相同Adam/余弦轨迹，候选开关默认全部关闭。"""
    scale = np.ones((config["nz"], 1), dtype="float32") if bounded else inc.depth_scale(config)
    model = ScaledGrid(velocity, data["rho"], config, scale, device)
    survey = imaging.make_survey(data, config, data["wavelet_11"])
    observation = imaging.SeismicData(survey)
    observation.data = {"p": data["p_11"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=8.0)
    optimizer.register_step_post_hook(model.after_update)

    def lr_multiplier(step):
        """输入本实验步号；输出原正式11Hz入口(全局60/140)余弦学习率倍率。"""
        return (1.5 + 0.5 * (8.0 - 1.5) * (1.0 + math.cos(math.pi * (60 + step) / 140.0))) / 8.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    coefficient = 0.0 if disable_tv else qc["tv_weights"]["11"]["final_weight"]
    regularizer = (
        None
        if disable_tv
        else inc.DepthTaperTV(config, coefficient, spatial_weights=weights if adaptive_tv else None)
    )
    if bounded:
        processor = imaging.GradProcessor(
            grad_smooth=0,
            norm_grad=False,
            forw_illumination=True,
            bounded_illumination=True,
            illumination_power=0.5,
            illumination_floor=0.05,
            illumination_max_gain=5.0,
            illumination_span=80,
        )
    else:
        processor = inc.PhysicalIllumination(config)
    function, _ = s3.data_loss(data, config, 11, device)
    fwi = DiagnosticFWI(
        propagator=inc.make_propagator(model, survey, device, config),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=function,
        obs_data=observation,
        gradient_processor=processor,
        regularization_fn=regularizer,
        regularization_weights_x=[0.25, 0.0],
        regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False,
        cache_result=True,
        cache_result_epoch=1,
    )
    fwi.s3_config = config
    fwi.s3_data = data
    fwi.s3_coefficient = coefficient
    fwi.s3_weights = weights if adaptive_tv else None
    fwi.s3_bounded = bounded
    fwi.s3_case = case
    return fwi, optimizer, scheduler


def run_case(case, smoke, device, segments, disable_tv, adaptive_tv, bounded):
    """输入显式A–E配置；执行同一11Hz入口2/50轮，逐5轮原子检查点并保留优化器与梯度数组。"""
    if (disable_tv, adaptive_tv, bounded) != POLICIES[case]:
        raise RuntimeError("组名与显式算法开关不一致")
    data, config, qc = s3.load_case(smoke)
    velocity, _, start_path = s3.snapshot("band8_end", data)
    out = s3.ROOT / "short_runs" / ("smoke" if smoke else "formal") / f"case_{case}"
    out.mkdir(parents=True, exist_ok=True)
    weights = None
    calibration = None
    if adaptive_tv:
        calibration = s3.ROOT / "calibration" / ("smoke" if smoke else "formal")
        with np.load(calibration / "weights.npz") as archive:
            weights = archive["spatial_weights"]
    inputs = [
        inc.ROOT / "data.npz",
        inc.ROOT / "config.json",
        start_path,
        Path(__file__),
        Path(s3.__file__),
        Path(inc.__file__),
        Path("ADFWI/propagator/gradient_process.py").resolve(),
    ]
    if calibration:
        inputs += [calibration / "weights.npz", calibration / "summary.json"]
    recipe = dict(
        case=case,
        smoke=smoke,
        updates=2 if smoke else 50,
        band_hz=11,
        start="frozen Incremental band8 end; fresh Adam as original band11 entry",
        seed=small.SEED,
        shot_order=data["source_x"].tolist(),
        shots=len(data["source_x"]),
        receivers=len(data["receiver_x"]),
        disable_tv=disable_tv,
        adaptive_tv=adaptive_tv,
        bounded_illumination=bounded,
        empirical_depth_multiplier="replaced by unit scale" if bounded else "original .5 to 3.5",
        illumination_parameters=(
            dict(power=0.5, floor=0.05, max_gain=5.0, span=80)
            if bounded
            else "original inverse square"
        ),
        lr="original global60:110 of140, lr8 to1.5",
        checkpoint_segments=segments,
        inputs=inc.fingerprint(inputs),
    )
    validate_recipe(out / "recipe.json", recipe)
    if (out / "metrics.json").is_file():
        return
    if not smoke:
        gates = inc.read_json(s3.ROOT / "consistency/summary.json")
        if not all(gates["gates"].values()):
            raise RuntimeError("冒烟/梯度/单双卡门槛尚未全部通过")
    torch.manual_seed(small.SEED)
    np.random.seed(small.SEED)
    fwi, optimizer, scheduler = make_fwi(
        velocity, data, config, qc, device, case, disable_tv, adaptive_tv, bounded, weights
    )
    fwi.s3_count = 0
    fwi.s3_rows = []
    fwi.s3_output = out
    fwi.s3_smoke = smoke
    if (out / "checkpoint.pt").is_file():
        # 原子checkpoint先于history写入；恢复计数必须以其优化器/模型状态为准。
        restored = torch.load(out / "checkpoint.pt", map_location="cpu")
        fwi.s3_count = len(restored["models"])
        del restored
        fwi.s3_rows = inc.read_json(out / "update_statistics.json")
        fwi.s3_rows = [row for row in fwi.s3_rows if row["update"] <= fwi.s3_count]
    optimizer.register_step_post_hook(fwi.record_update)
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    velocity, losses, seconds = coarse.distributed_iterate(
        fwi, optimizer, scheduler, out, recipe["updates"], 0, device, segments
    )
    coefficient = fwi.s3_coefficient
    del fwi, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    final = s3.objective_value(velocity, data, config, 11, coefficient, device, weights)
    independent_checks = None
    if not smoke:
        # 终态另做独立反传，核验训练记录中以总梯度减TV提取数据梯度的分解口径。
        independent = s3.raw_gradients(
            velocity, data, config, 11, coefficient, device, segments, weights
        )
        actual_scale = (
            np.ones((config["nz"], 1), dtype="float32") if bounded else inc.depth_scale(config)
        )
        fields = {key: value for key, value in independent.items() if isinstance(value, np.ndarray)}
        fields["parameter_scale"] = actual_scale
        fields["parameter_gradient_raw"] = fields["total_gradient"] * actual_scale
        multiplier = s3.illumination_multiplier(fields["illumination"], config, bounded)
        for component in ("data", "tv", "total"):
            fields[f"processed_{component}_gradient"] = fields[f"{component}_gradient"] * multiplier
        fields["velocity_before"] = velocity
        small.save_npz(out / "final_independent_gradients.npz", **fields)
        s3.save_table(
            out / "final_layer_statistics", s3.regional_statistics(velocity, fields, data)
        )
        independent_checks = dict(
            decomposition_relative_error=independent["decomposition_relative_error"]
        )
        if independent_checks["decomposition_relative_error"] >= 1.0e-5:
            raise RuntimeError("终态独立数据/TV反传分解未通过")
    metrics = coarse.model_metrics(velocity, data, config)
    metrics.update(
        case=case,
        smoke=smoke,
        updates=len(losses),
        seconds=time.perf_counter() - begin,
        iteration_block_seconds=seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        final_objective=final,
        native_loss_increases=int(np.sum(np.diff(losses) > 0)),
        device=device,
        independent_gradient_checks=independent_checks,
    )
    small.save_npz(out / "final.npz", vp=velocity)
    small.save_json(out / "metrics.json", metrics)
    print(metrics, flush=True)


def consistency(device, segments):
    """输入单卡；验证带空间权TV与数据/总参数链的中心差分、所有冒烟组及默认兼容。"""
    folder = s3.ROOT / "consistency"
    folder.mkdir(exist_ok=True)
    data, config, qc = s3.load_case(True)
    velocity, _, _ = s3.snapshot("band8_end", data)
    with np.load(s3.ROOT / "calibration/smoke/weights.npz") as archive:
        weights = archive["spatial_weights"]
    coefficient = qc["tv_weights"]["11"]["final_weight"]
    raw = s3.raw_gradients(velocity, data, config, 11, coefficient, device, segments, weights)
    checks = {}
    for name in ("data", "adaptive_tv", "total"):
        gradient = (
            raw["data_gradient"]
            if name == "data"
            else raw["tv_gradient"] if name == "adaptive_tv" else raw["total_gradient"]
        )
        direction = gradient / max(abs(gradient).max(), 1.0e-30)
        analytic = float(np.sum(gradient.astype("float64") * direction))
        values = []
        for sign in (-1.0, 1.0):
            parts = s3.objective_value(
                velocity + sign * direction, data, config, 11, coefficient, device, weights
            )
            values.append(
                parts["data"]
                if name == "data"
                else parts["tv"] if name == "adaptive_tv" else sum(parts.values())
            )
        numerical = (values[1] - values[0]) / 2.0
        error = abs(numerical - analytic) / max(abs(analytic), 1.0e-30)
        checks[name] = dict(autodiff=analytic, finite_difference=numerical, relative_error=error)
    small.save_json(folder / "finite_difference.json", checks)
    smoke_checks = {}
    for case in POLICIES:
        path = s3.ROOT / "short_runs/smoke" / f"case_{case}" / "metrics.json"
        smoke_checks[case] = path.is_file() and inc.read_json(path)["updates"] == 2
    gates = dict(
        default_preconditioner_unchanged=inc.read_json(
            s3.ROOT / "logs/preconditioner_default_qc.json"
        )["passed"],
        default_tv_unchanged=inc.read_json(s3.ROOT / "logs/tv_interface_default_qc.json")["passed"],
        finite_difference=all(row["relative_error"] < 0.01 for row in checks.values()),
        gradient_decomposition=raw["decomposition_relative_error"] < 1.0e-5
        and raw["chain_relative_error"] < 1.0e-5,
        five_smoke_runs=all(smoke_checks.values()),
        batch_invariant=inc.read_json(s3.ROOT / "tv_balance/smoke/batch_consistency.json")[
            "passed"
        ],
        single_dual_gpu_consistent_with_fixed_shot_arithmetic=inc.read_json(
            s3.ROOT / "consistency/ddp.json"
        )["passed"],
    )
    small.save_json(
        folder / "summary.json", dict(gates=gates, checks=checks, smoke_cases=smoke_checks)
    )
    print(gates, flush=True)
    if not all(gates.values()):
        raise RuntimeError("S3前置一致性门槛失败")


def ddp_check(device, segments):
    """输入两卡配置；调用独立FP32/FP64审计，以物理速度单位核查Adam更新。"""
    from check_s3_ddp_precision import run

    run(segments)


def report(smoke):
    """输入五组短程结果；输出统一色标、区域热图、低高波数误差及多维指标，不按单一loss选型。"""
    root = s3.ROOT / "short_runs" / ("smoke" if smoke else "formal")
    data, config, _ = s3.load_case(smoke)
    start, _, _ = s3.snapshot("band8_end", data)
    cases = [("True", data["vp_true"]), ("Common start", start)]
    summary = {}
    records = []
    kx = np.fft.fftfreq(config["nx"], 20.0)[None, :]
    kz = np.fft.fftfreq(config["nz"], 20.0)[:, None]
    low_mask = np.sqrt(kx**2 + kz**2) <= 1.0 / 800.0
    for case in POLICIES:
        folder = root / f"case_{case}"
        metrics = inc.read_json(folder / "metrics.json")
        with np.load(folder / "final.npz") as archive:
            velocity = archive["vp"]
        cases.append((case, velocity))
        error = velocity - data["vp_true"]
        low = np.fft.ifft2(np.fft.fft2(error) * low_mask).real
        high = error - low
        metrics["low_wavenumber_rmse_m_s"] = small.rms(low)
        metrics["high_wavenumber_rmse_m_s"] = small.rms(high)
        metrics["spectrum"] = inc.hd.spectrum_metrics(
            velocity, data["vp_true"], data["x_m"], data["z_m"]
        )
        metrics["regional_errors"] = []
        for zlo in np.arange(500, 3500, 400):
            for xlo in np.arange(5000, 12961, 1000):
                mask = np.ix_(
                    (data["z_m"] >= zlo) & (data["z_m"] < zlo + 400),
                    (data["x_m"] >= xlo) & (data["x_m"] < xlo + 1000),
                )
                metrics["regional_errors"].append(
                    dict(
                        z_min_m=int(zlo),
                        x_min_m=int(xlo),
                        rmse_m_s=small.rms(error[mask]),
                        bias_m_s=float(error[mask].mean()),
                    )
                )
        summary[case] = metrics
        diagnostic_curves = []
        for diagnostic in sorted((folder / "diagnostics").glob("update_*.npz")):
            with np.load(diagnostic) as archive:
                fields = dict(archive)
            if "parameter_scale" not in fields:
                fields["parameter_scale"] = (
                    np.ones((config["nz"], 1), dtype="float32")
                    if case in ("D", "E")
                    else inc.depth_scale(config)
                )
            stats = s3.regional_statistics(fields["velocity_before"], fields, data)
            for row in stats:
                row["update"] = int(diagnostic.stem.split("_")[-1])
            diagnostic_curves.extend(stats)
        if diagnostic_curves:
            s3.save_table(folder / "gradient_regions", diagnostic_curves)
            small.save_json(folder / "gradient_regions.json", diagnostic_curves)
            last_folder = folder / "final_gradient_plots"
            last_folder.mkdir(exist_ok=True)
            independent_path = folder / "final_independent_gradients.npz"
            if independent_path.is_file():
                with np.load(independent_path) as archive:
                    fields = dict(archive)
                stats = s3.regional_statistics(fields["velocity_before"], fields, data)
            s3.gradient_plots(last_folder, fields, data, stats)
        small.save_npz(
            folder / "wavenumber_error.npz",
            low_error=low,
            high_error=high,
            radial_cutoff_cycles_m=1.0 / 800.0,
        )
    small.save_json(root / "summary.json", summary)
    lines = [
        "# S3 single-band 50-update ablation",
        "",
        "Identical frozen band8-end start, 11Hz observations, Adam and original global cosine schedule. D/E replace the empirical depth scale with unit scale.",
        "Spectral split: orthogonal FFT radial cutoff 1/800 m; finite-domain periodic convention.",
        "",
        "| Case | Center RMSE | Center deep RMSE | Low-k RMSE | High-k RMSE | Final data objective | Final TV | Seconds | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, m in summary.items():
        lines.append(
            f"| {case} | {m['center']['rmse_m_s']:.2f} | {m['center']['deep_rmse_m_s']:.2f} | {m['low_wavenumber_rmse_m_s']:.2f} | {m['high_wavenumber_rmse_m_s']:.2f} | {m['final_objective']['data']:.5g} | {m['final_objective']['tv']:.5g} | {m['seconds']:.1f} | {m['peak_allocated_bytes']/2**30:.2f} |"
        )
    (root / "metrics_table.md").write_text("\n".join(lines) + "\n")
    plt = small.plt
    x, z = data["x_m"], data["z_m"]
    extent = [x[0], x[-1], z[-1], z[0]]
    for filename, zoom in [
        ("velocity_error_comparison.png", False),
        ("deep_zoom_comparison.png", True),
    ]:
        rows = z >= 2000 if zoom else np.ones(len(z), dtype=bool)
        cols = (x >= 6000) & (x <= 12000) if zoom else np.ones(len(x), dtype=bool)
        mask = np.ix_(rows, cols)
        limits = [x[cols][0], x[cols][-1], z[rows][-1], z[rows][0]]
        fig, axes = plt.subplots(2, len(cases), figsize=(3.2 * len(cases), 6), layout="constrained")
        for j, (label, velocity) in enumerate(cases):
            v = axes[0, j].imshow(
                velocity[mask], extent=limits, aspect="auto", cmap="jet", vmin=1400, vmax=4800
            )
            e = axes[1, j].imshow(
                (velocity - data["vp_true"])[mask],
                extent=limits,
                aspect="auto",
                cmap="seismic",
                vmin=-1000,
                vmax=1000,
            )
            axes[0, j].set_title(label)
            axes[1, j].set_xlabel("x (m)")
        fig.colorbar(v, ax=axes[0, :], label="Vp (m/s)")
        fig.colorbar(e, ax=axes[1, :], label="Vp error (m/s)")
        axes[0, 0].set_ylabel("z (m)")
        axes[1, 0].set_ylabel("z (m)")
        if smoke:
            fig.suptitle("SMOKE ONLY: 2 updates per case")
        fig.savefig(root / filename, dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    for j, case in enumerate(POLICIES):
        rows = summary[case]["regional_errors"]
        a = np.array([r["rmse_m_s"] for r in rows]).reshape(8, 8)
        b = np.array([r["bias_m_s"] for r in rows]).reshape(8, 8)
        x_edges = np.r_[np.arange(5000.0, 12960.0, 1000.0), 12960.0]
        z_edges = np.r_[np.arange(500.0, 3500.0, 400.0), 3500.0]
        r = axes[0, j].pcolormesh(
            x_edges, z_edges, a, vmin=0, vmax=1000, cmap="magma", shading="flat"
        )
        q = axes[1, j].pcolormesh(
            x_edges, z_edges, b, vmin=-800, vmax=800, cmap="seismic", shading="flat"
        )
        axes[0, j].invert_yaxis()
        axes[1, j].invert_yaxis()
        axes[0, j].set_title(case)
        axes[1, j].set_xlabel("x (m)")
    fig.colorbar(r, ax=axes[0, :], label="RMSE m/s")
    fig.colorbar(q, ax=axes[1, :], label="Bias m/s")
    fig.savefig(root / "regional_rmse_bias.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for case in POLICIES:
        rows = inc.read_json(root / f"case_{case}" / "update_statistics.json")
        for ax, key in zip(
            axes, ("center_rmse_m_s", "bottom500_center_rmse_m_s", "bottom500_center_bias_m_s")
        ):
            ax.plot([r["update"] for r in rows], [r[key] for r in rows], label=case)
            ax.set_title(key)
            ax.set_xlabel("update")
            ax.legend()
    fig.savefig(root / "deep_recovery_history.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for case in POLICIES:
        rows = inc.read_json(root / f"case_{case}" / "gradient_regions.json")
        selected = [row for row in rows if row["region"] == "center" and row["z_min_m"] == 3000.0]
        for ax, key in zip(axes, ("tv_data_norm_ratio", "cos_data_tv", "cos_negative_tv_error")):
            ax.plot([r["update"] for r in selected], [r[key] for r in selected], "-o", label=case)
            ax.set_title(key)
            ax.set_xlabel("update")
            ax.legend()
    fig.savefig(root / "gradient_balance_history.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 5, figsize=(17, 4), layout="constrained")
    updates = []
    for case in POLICIES:
        paths = sorted((root / f"case_{case}" / "diagnostics").glob("update_*.npz"))
        with np.load(paths[-1]) as archive:
            updates.append(archive["delta_v_total"])
    bound = max(float(np.quantile(abs(update), 0.99)) for update in updates)
    for ax, case, update in zip(axes, POLICIES, updates):
        artist = ax.imshow(
            update, extent=extent, aspect="auto", cmap="seismic", vmin=-bound, vmax=bound
        )
        ax.set_title(f"{case}: last actual update")
        ax.set_xlabel("x (m)")
    fig.colorbar(artist, ax=axes, label="m/s")
    fig.savefig(root / "actual_velocity_updates.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    for column, case in enumerate(POLICIES):
        with np.load(root / f"case_{case}" / "wavenumber_error.npz") as archive:
            low = archive["low_error"]
            high = archive["high_error"]
        for row, error in enumerate((low, high)):
            artist = axes[row, column].imshow(
                error, extent=extent, aspect="auto", cmap="seismic", vmin=-1000.0, vmax=1000.0
            )
            axes[row, column].set_title(
                f"{case}: "
                + ("low k, wavelength >=800m" if row == 0 else "high k, wavelength <800m")
            )
            axes[row, column].set_xlabel("x (m)")
    fig.colorbar(artist, ax=axes, label="Velocity error (m/s), common scale")
    axes[0, 0].set_ylabel("z (m)")
    axes[1, 0].set_ylabel("z (m)")
    fig.savefig(root / "low_high_wavenumber_error.png", dpi=160)
    plt.close(fig)
    if not smoke:
        changes = s3.freeze_check()
        small.save_json(
            s3.ROOT / "historical_outputs_check.json", dict(passed=not changes, changes=changes)
        )
        if changes:
            raise RuntimeError("冻结结果发生变化")
        findings = [
            "# S3 measured assessment",
            "",
            "This is a single-band 50-update experiment. No module is automatically promoted to the formal multiband workflow.",
            "A/B/C retain the original depth scaling. D/E replace both the illumination rule and the empirical depth scale; they test that replacement package.",
            "",
            "| Case | Center bottom500 RMSE | Center bottom500 Bias | High-k error | Spectral coherence | Last center bottom500 TV/data |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        final_rows = {}
        for case, m in summary.items():
            history = inc.read_json(root / f"case_{case}" / "update_statistics.json")
            regions = inc.read_json(root / f"case_{case}" / "gradient_regions.json")
            selected = [
                row for row in regions if row["region"] == "center" and row["z_min_m"] == 3000.0
            ][-1]
            final_rows[case] = history[-1]
            findings.append(
                f"| {case} | {history[-1]['bottom500_center_rmse_m_s']:.3f} | {history[-1]['bottom500_center_bias_m_s']:.3f} | {m['high_wavenumber_rmse_m_s']:.3f} | {m['spectrum']['spectral_coherence']:.5f} | {selected['tv_data_norm_ratio']:.5g} |"
            )
        findings += [
            "",
            "Comparisons use bottom500 recovery, high-k error and structural phase coherence together, not objective magnitude alone.",
        ]
        recommendations = {}
        for candidate, reference, description in [
            ("B", "A", "TV-off diagnostic"),
            ("C", "A", "adaptive TV"),
            ("D", "A", "bounded illumination replacement"),
            ("E", "C", "bounded illumination with adaptive TV"),
        ]:
            candidate_row, reference_row = final_rows[candidate], final_rows[reference]
            recovery = (
                candidate_row["bottom500_center_rmse_m_s"]
                / reference_row["bottom500_center_rmse_m_s"]
                - 1.0
            )
            high_change = (
                summary[candidate]["high_wavenumber_rmse_m_s"]
                / summary[reference]["high_wavenumber_rmse_m_s"]
                - 1.0
            )
            coherence_change = (
                summary[candidate]["spectrum"]["spectral_coherence"]
                - summary[reference]["spectrum"]["spectral_coherence"]
            )
            worth_followup = recovery < -0.01 and high_change <= 0.02 and coherence_change >= -0.02
            recommendations[candidate] = dict(
                reference=reference,
                bottom500_relative_change=recovery,
                high_k_relative_change=high_change,
                spectral_coherence_change=coherence_change,
                worth_controlled_followup=worth_followup,
            )
            findings.append(
                f"- {description} ({candidate}/{reference}): bottom500 RMSE {100*recovery:+.2f}%, high-k error {100*high_change:+.2f}%, coherence {coherence_change:+.4f}; "
                + (
                    "passes the stated follow-up screen."
                    if worth_followup
                    else "does not pass all follow-up criteria."
                )
            )
        findings += [
            "",
            "B is diagnostic only and is never promoted as a formal TV-free algorithm.",
            "The follow-up screen is a transparent decision aid, not proof of a unique cause. Geometry sensitivities and gradient directions must also be assessed.",
            "Recorded timings include actual device conditions; concurrent unrelated GPU workloads can affect throughput.",
        ]
        geometry_path = s3.ROOT / "illumination/formal/summary.json"
        if geometry_path.is_file():
            geometry = inc.read_json(geometry_path)
            findings += ["", "Geometry aperture comparison (C/B), same true exterior geology:"]
            for region in ("center_deep", "left_bottom", "right_bottom"):
                values = {
                    name: next(
                        row["jacobian_rms"]
                        for row in geometry["records"]
                        if row["geometry"] == name and row["region"] == region
                    )
                    for name in ("GEO-B", "GEO-C")
                }
                totals = {
                    name: next(
                        row["jacobian_total_norm"]
                        for row in geometry["records"]
                        if row["geometry"] == name and row["region"] == region
                    )
                    for name in ("GEO-B", "GEO-C")
                }
                findings.append(
                    f"- {region}: total directional Jacobian norm C/B = {totals['GEO-C']/totals['GEO-B']:.3f}; RMS per trace C/B = {values['GEO-C']/values['GEO-B']:.3f}."
                )
            findings += [
                "Aperture sensitivity gains and residual recovery under reduced TV together bound the role of illumination; four local directions do not identify the full Jacobian nullspace."
            ]
        (root / "assessment.md").write_text("\n".join(findings) + "\n")
        small.save_json(root / "followup_screen.json", recommendations)
    print("S3 short report completed", root, flush=True)


def main():
    """默认A且候选算法全关闭；正式命令只允许50轮单频段，torchrun仅用于独立一致性校验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "run", "consistency", "ddp-check", "report"))
    parser.add_argument("--case", choices=POLICIES, default="A")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--disable-tv", action="store_true")
    parser.add_argument("--adaptive-tv", action="store_true")
    parser.add_argument("--bounded-illumination", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--checkpoint-segments", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "ddp-check":
        (s3.ROOT / "consistency").mkdir(exist_ok=True)
        ddp_check(args.device, args.checkpoint_segments)
        return
    torch.cuda.set_device(args.device)
    lock_folder = s3.ROOT / "locks"
    lock_folder.mkdir(exist_ok=True)
    label = f"{args.stage}_{args.case}_{args.smoke}"
    with (lock_folder / f"{label}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "calibrate":
            calibrate(args.smoke, args.device, args.checkpoint_segments)
        elif args.stage == "run":
            run_case(
                args.case,
                args.smoke,
                args.device,
                args.checkpoint_segments,
                args.disable_tv,
                args.adaptive_tv,
                args.bounded_illumination,
            )
        elif args.stage == "consistency":
            consistency(args.device, args.checkpoint_segments)
        elif args.stage == "report":
            report(args.smoke)


if __name__ == "__main__":
    main()
