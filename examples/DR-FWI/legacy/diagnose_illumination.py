"""S3-2：真实Marmousi侧向扩域/孔径诊断，区分源波场能量与局部Jacobian方向灵敏度。"""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import butter, sosfilt
import torch
import sc_wsuot_s3_utils as s3

inc, small, coarse, imaging = s3.inc, s3.small, s3.coarse, s3.imaging
WINDOWS = {
    "shallow": (9000.0, 1100.0),
    "center_deep": (9000.0, 3100.0),
    "left_bottom": (6000.0, 3100.0),
    "right_bottom": (12000.0, 3100.0),
}


def geometry_data(name, smoke, nt=6000):
    """输入GEO-A/B/C；输出真实20m模型和物理坐标，B扩域保留炮检，C同密度扩孔径。"""
    old, config, _ = s3.load_case(False)
    config = dict(config, nt=nt)
    original_source = 5000.0 + old["source_x"] * 20.0
    original_receiver = 5000.0 + old["receiver_x"] * 20.0
    if name == "GEO-A":
        x = old["x_m"]
        truth = old["vp_true"]
        density = old["rho"]
        sources, receivers = original_source, original_receiver
    else:
        # 两侧各1km真实扩域；更左侧3.0–3.4km有约1028m/s低速体，20m/11Hz采样不足。
        x = np.arange(4000.0, 13960.0 + 1.0, 20.0)
        z = old["z_m"]
        native = coarse.load_marmousi_model(str(coarse.MODEL_DIR))
        if (
            x.min() < native["x"].min()
            or x.max() > native["x"].max()
            or z.min() < native["y"].min()
            or z.max() > native["y"].max()
        ):
            raise RuntimeError("请求的真实地质范围超出原始Marmousi模型")
        sampled = coarse.resample_marmousi_model(x, z, native)
        truth, density = sampled["vp"].T.astype("float32"), sampled["rho"].T.astype("float32")
        overlap_start = round((old["x_m"][0] - x[0]) / 20.0)
        np.testing.assert_allclose(
            truth[:, overlap_start : overlap_start + len(old["x_m"])],
            old["vp_true"],
            rtol=0.0,
            atol=0.002,
        )
        del native, sampled
        if name == "GEO-B":
            sources, receivers = original_source, original_receiver
        else:
            spacing = float(np.median(np.diff(original_source)))
            np.testing.assert_allclose(np.diff(original_source), spacing, rtol=0.0, atol=0.001)
            sources = np.arange(
                original_source[0] - np.floor((original_source[0] - x[0]) / spacing) * spacing,
                x[-1] + 0.01,
                spacing,
            )
            receivers = np.arange(x[0], x[-1] + 0.01, 40.0)
    if smoke:
        selected = np.round(np.linspace(0, len(original_source) - 1, 6)).astype(int)
        sources = (
            original_source[selected]
            if name != "GEO-C"
            else np.unique(np.r_[sources[:2], original_source[selected], sources[-2:]])
        )
        selected = np.round(np.linspace(0, len(original_receiver) - 1, 64)).astype(int)
        receivers = (
            original_receiver[selected]
            if name != "GEO-C"
            else np.unique(np.r_[receivers[:20:5], original_receiver[selected], receivers[-20::5]])
        )
    source_indices = np.rint((sources - x[0]) / 20.0).astype(int)
    receiver_indices = np.rint((receivers - x[0]) / 20.0).astype(int)
    np.testing.assert_allclose(x[source_indices], sources, atol=0.001)
    np.testing.assert_allclose(x[receiver_indices], receivers, atol=0.001)
    offsets = abs(sources[:, None] - receivers[None, :])
    wavelet = np.pad(old["wavelet_11"], (0, nt - len(old["wavelet_11"])))
    wavelet8 = sosfilt(
        butter(8, 8.0, fs=1 / config["dt_s"], btype="lowpass", output="sos"), wavelet
    )
    config.update(
        nx=len(x),
        nz=len(old["z_m"]),
        x_start_m=float(x[0]),
        shots=len(sources),
        receivers=len(receivers),
        geometry=name,
        smoke=smoke,
        baseline="native true geology on entire available domain; not recovered/oracle extension",
        comparison_roi_m=[5000.0, 12960.0, 500.0, 3500.0],
        source_positions_m=sources.tolist(),
        receiver_positions_m=receivers.tolist(),
    )
    if truth.min() < 1400.0 or truth.max() > 4800.0:
        raise RuntimeError("真实扩域超出已检查速度范围，禁止裁剪真值或跳过采样门槛")
    config["vp_true_range_m_s"] = [float(truth.min()), float(truth.max())]
    data = dict(
        x_m=x,
        z_m=old["z_m"],
        vp_true=truth,
        rho=density,
        source_x=source_indices,
        receiver_x=receiver_indices,
        offset_m=offsets,
        stage1_mask=offsets >= 1600.0,
        t=np.arange(nt) * config["dt_s"],
        wavelet_11=wavelet,
        wavelet_8=wavelet8,
    )
    return data, config


def forward(velocity, data, config, wavelet, device):
    """输入SI模型及子波；输出压力与源波场累计平方能量，后者不含接收器Jacobian信息。"""
    model = imaging.make_model(velocity, data["rho"], config, device, trainable=False)
    survey = imaging.make_survey(data, config, wavelet)
    prop = inc.make_propagator(model, survey, device, config)
    with torch.no_grad():
        output = prop.forward(checkpoint_segments=0)
    pressure = output["p"].cpu().numpy()
    energy = output["forward_wavefield_p"].cpu().numpy()
    if not np.isfinite(pressure).all():
        raise RuntimeError("几何正演出现非有限值")
    del model, prop, output
    gc.collect()
    torch.cuda.empty_cache()
    return pressure, energy


def geometry_qc(data, config, device):
    """输入真实几何；检查CFL/采样、3炮厚边界收敛、均匀介质尾波、9s与12s记录尾部。"""
    indices = np.unique([0, len(data["source_x"]) // 2, len(data["source_x"]) - 1])
    local = s3.subset_shots(data, indices)
    reference_cfg = dict(config, nabc=320, pml_power=2, pml_reflection=1.0e-6)
    reference, _ = forward(data["vp_true"], local, reference_cfg, data["wavelet_11"], device)
    records = []
    selected = None
    for cells in (160, 240, 320):
        candidate = dict(config, nabc=cells)
        pressure, _ = forward(data["vp_true"], local, candidate, data["wavelet_11"], device)
        uniform, _ = forward(
            np.full_like(data["vp_true"], 4800.0), local, candidate, data["wavelet_11"], device
        )
        error = s3.relative_error(pressure, reference)
        tail = small.rms(uniform[:, -100:]) / small.rms(uniform[:, : config["nt"] // 2])
        record = dict(
            nabc=cells,
            relative_to_320_native=error,
            uniform_tail_ratio=tail,
            passed=error < 0.01 and tail < 0.01,
        )
        records.append(record)
        if record["passed"]:
            selected = cells
            break
    if selected is None:
        raise RuntimeError("扩域几何PML检查失败")
    config["nabc"] = selected
    # 12s参考检查9s记录尾部；只延长记录与子波补零，不更换源谱或波动方程。
    long_config = dict(config, nt=8000)
    long_data = dict(local, t=np.arange(8000) * config["dt_s"])
    long_wavelet = np.pad(data["wavelet_11"], (0, 8000 - len(data["wavelet_11"])))
    long_pressure, _ = forward(data["vp_true"], long_data, long_config, long_wavelet, device)
    total = float(np.sum(long_pressure.astype("float64") ** 2))
    fraction_after_9 = float(
        np.sum(long_pressure[:, 6000:].astype("float64") ** 2) / max(total, 1.0e-30)
    )
    fraction_after_6 = float(
        np.sum(long_pressure[:, 4000:].astype("float64") ** 2) / max(total, 1.0e-30)
    )
    time_error = s3.relative_error(long_pressure[:, : config["nt"]], pressure)
    tail_last_second = float(
        np.sum(long_pressure[:, -667:].astype("float64") ** 2) / max(total, 1.0e-30)
    )
    if fraction_after_9 >= 0.01 or tail_last_second >= 0.001:
        raise RuntimeError("9s记录不足；须重新设计记录长度，禁止截断继续比较")
    # 使用同一波形计算实际有效频率，而非仅使用标称11Hz判断采样。
    power = abs(np.fft.rfft(data["wavelet_11"], 32768)) ** 2
    frequencies = np.fft.rfftfreq(32768, config["dt_s"])
    f99 = float(frequencies[np.searchsorted(np.cumsum(power), 0.99 * power.sum())])
    ppw = 1400.0 / (20.0 * f99)
    cfl = 4800.0 * config["dt_s"] / 20.0
    if ppw < 6.0 or cfl >= 0.5 or time_error >= 1.0e-5:
        raise RuntimeError("空间采样/CFL/记录前缀一致性失败")
    return dict(
        pml_records=records,
        nabc=selected,
        source_f99_hz=f99,
        bound_ppw=ppw,
        cfl_axial=cfl,
        energy_after_6_s=fraction_after_6,
        energy_after_9_s=fraction_after_9,
        energy_last_second_12s=tail_last_second,
        record_prefix_relative_error=time_error,
        passed=True,
    )


def run_geometry(root, name, smoke, device):
    """输入几何名；输出同600m直径扰动的1%/2%中心差分方向灵敏度、线性一致性及能量照明。"""
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").is_file():
        return
    data, config = geometry_data(name, smoke)
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    qc = geometry_qc(data, config, device)
    small.save_json(folder / "config.json", config)
    small.save_json(folder / "qc.json", qc)
    pressure, illumination = forward(data["vp_true"], data, config, data["wavelet_11"], device)
    replay8, _ = forward(data["vp_true"], data, config, data["wavelet_8"], device)
    filtered = sosfilt(
        butter(8, 8.0, fs=1 / config["dt_s"], btype="lowpass", output="sos"), pressure, axis=1
    ).astype("float32")
    replay_error = s3.relative_error(replay8, filtered)
    if replay_error >= 1.0e-4:
        raise RuntimeError("扩域频段回放未通过")
    small.save_npz(
        folder / "models_and_illumination.npz",
        vp_true=data["vp_true"],
        rho=data["rho"],
        x_m=data["x_m"],
        z_m=data["z_m"],
        source_x=data["source_x"],
        receiver_x=data["receiver_x"],
        source_energy=illumination,
        source_energy_per_shot=illumination / len(data["source_x"]),
    )
    records = []
    xx, zz = np.meshgrid(data["x_m"], data["z_m"])
    for region, (center_x, center_z) in WINDOWS.items():
        radius = np.sqrt((xx - center_x) ** 2 + (zz - center_z) ** 2)
        window = np.where(
            radius < 300.0, 0.5 * (1.0 + np.cos(np.pi * np.minimum(radius, 300.0) / 300.0)), 0.0
        ).astype("float32")
        direction = data["vp_true"] * window
        derivatives = []
        amplitudes = {}
        for fraction in (0.01, 0.02):
            plus, _ = forward(
                data["vp_true"] + fraction * direction, data, config, data["wavelet_11"], device
            )
            minus, _ = forward(
                data["vp_true"] - fraction * direction, data, config, data["wavelet_11"], device
            )
            derivative = (plus - minus) / (2.0 * fraction)
            curvature = (plus + minus - 2.0 * pressure) / (fraction**2)
            amplitudes[str(fraction)] = dict(
                derivative_l2_time=float(
                    np.sqrt(config["dt_s"]) * np.linalg.norm(derivative.astype("float64"))
                ),
                derivative_rms_per_trace=float(
                    np.sqrt(
                        config["dt_s"]
                        * np.sum(derivative.astype("float64") ** 2)
                        / (len(data["source_x"]) * len(data["receiver_x"]))
                    )
                ),
                even_to_odd_ratio=float(
                    np.linalg.norm(plus + minus - 2 * pressure)
                    / max(np.linalg.norm(plus - minus), 1.0e-30)
                ),
            )
            small.save_npz(
                folder / f"{region}_{fraction:.2f}_sensitivity.npz",
                jacobian_direction_per_fraction=derivative,
                perturbation_direction_m_s=direction,
                window=window,
                curvature_rms_per_trace=np.sqrt(np.mean(curvature.astype("float64") ** 2, axis=1)),
            )
            derivatives.append(derivative)
        linearity = s3.relative_error(derivatives[1], derivatives[0])
        record = dict(
            region=region,
            center_m=[center_x, center_z],
            diameter_m=600.0,
            linearity_relative_error=linearity,
            passed=linearity < 0.05,
            source_energy_per_shot=float(
                np.sum(illumination * window) / max(window.sum(), 1.0e-30) / len(data["source_x"])
            ),
            sensitivity=amplitudes,
            meaning="Jacobian times a specified local velocity direction, not full Jacobian diagonal",
        )
        records.append(record)
        print(name, record, flush=True)
        if not record["passed"]:
            raise RuntimeError("1%/2%局部扰动线性一致性未通过5%门槛")
        del derivatives, derivative, plus, minus, curvature
        gc.collect()
    summary = dict(
        geometry=name,
        smoke=smoke,
        records=records,
        replay_error=replay_error,
        qc=qc,
        seconds=time.perf_counter() - begin,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        native_geology="loaded true Vp/rho; no fabricated exterior; no inversion of exterior",
        errors_roi_m=[5000.0, 12960.0, 500.0, 3500.0],
    )
    small.save_json(folder / "summary.json", summary)
    print(name, "completed", summary["seconds"], flush=True)


def report(root):
    """输入三几何结果；输出灵敏度与能量分开比较的表图，并保存重叠原炮检方向导数一致性。"""
    summaries = {
        name: inc.read_json(root / name / "summary.json") for name in ("GEO-A", "GEO-B", "GEO-C")
    }
    records = []
    lines = [
        "# S3 geometry and local sensitivity",
        "",
        "True geology baseline; 600m diameter perturbations; derivatives per unit fractional Vp change. All metrics refer to original target support.",
        "",
        "| Geometry | Region | J total time norm | J directional RMS per trace | Source energy per shot | 1%/2% error |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, summary in summaries.items():
        for row in summary["records"]:
            records.append(
                dict(
                    geometry=name,
                    region=row["region"],
                    jacobian_rms=row["sensitivity"]["0.01"]["derivative_rms_per_trace"],
                    jacobian_total_norm=row["sensitivity"]["0.01"]["derivative_l2_time"],
                    source_energy=row["source_energy_per_shot"],
                    linearity=row["linearity_relative_error"],
                )
            )
            lines.append(
                f"| {name} | {row['region']} | {records[-1]['jacobian_total_norm']:.7g} | {records[-1]['jacobian_rms']:.7g} | {row['source_energy_per_shot']:.7g} | {row['linearity_relative_error']:.5g} |"
            )
    matched = {}
    configs = {name: inc.read_json(root / name / "config.json") for name in summaries}
    model_ranges = {}
    for name in summaries:
        with np.load(root / name / "models_and_illumination.npz") as archive:
            velocity = archive["vp_true"]
            x = archive["x_m"]
            model_ranges[name] = [float(velocity.min()), float(velocity.max())]
            if velocity.min() < 1400.0 or velocity.max() > 4800.0:
                raise RuntimeError("扩域真值超出已校验的速度界限，需重新检查CFL和空间采样")
            overlap = velocity[:, (x >= 5000.0) & (x <= 12960.0)]
            if name == "GEO-A":
                overlap_reference = overlap.copy()
            else:
                np.testing.assert_allclose(overlap, overlap_reference, atol=0.002, rtol=0.0)
    source_a = np.array(configs["GEO-A"]["source_positions_m"])
    receiver_a = np.array(configs["GEO-A"]["receiver_positions_m"])
    source_c = np.array(configs["GEO-C"]["source_positions_m"])
    receiver_c = np.array(configs["GEO-C"]["receiver_positions_m"])
    source_indices = [int(np.flatnonzero(np.isclose(source_c, v))[0]) for v in source_a]
    receiver_indices = [int(np.flatnonzero(np.isclose(receiver_c, v))[0]) for v in receiver_a]
    for region in WINDOWS:
        with np.load(root / "GEO-B" / f"{region}_0.01_sensitivity.npz") as a:
            reference = a["jacobian_direction_per_fraction"]
        with np.load(root / "GEO-C" / f"{region}_0.01_sensitivity.npz") as a:
            estimate = a["jacobian_direction_per_fraction"][source_indices][:, :, receiver_indices]
        matched[region] = s3.relative_error(estimate, reference)
    if configs["GEO-B"]["nabc"] != configs["GEO-C"]["nabc"] or max(matched.values()) >= 1.0e-4:
        raise RuntimeError(f"B/C重叠炮检方向导数不一致，不能归因为孔径差异：{matched}")
    small.save_json(
        root / "summary.json",
        dict(
            geometries=summaries,
            records=records,
            matched_B_C_jacobian_errors=matched,
            actual_vp_ranges_m_s=model_ranges,
            overlap_geology_matches=True,
            matched_forward_consistency_passed=True,
            caveat="Source energy and directional data sensitivity are different quantities; aperture gains include added traces.",
        ),
    )
    (root / "metrics_table.md").write_text("\n".join(lines) + "\n")
    plt = small.plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name in summaries:
        rows = [row for row in records if row["geometry"] == name]
        axes[0].plot(
            [row["region"] for row in rows], [row["jacobian_rms"] for row in rows], "-o", label=name
        )
        axes[1].plot(
            [row["region"] for row in rows],
            [row["source_energy"] for row in rows],
            "-o",
            label=name,
        )
    axes[0].set_ylabel("Jacobian directional RMS per trace")
    axes[1].set_ylabel("Source wavefield energy / shot")
    for ax in axes:
        ax.set_yscale("log")
        ax.legend()
        ax.tick_params(axis="x", rotation=20)
    fig.savefig(root / "local_sensitivity_comparison.png", dpi=170)
    plt.close(fig)
    from matplotlib.colors import LogNorm

    energy_maps = {}
    for name in summaries:
        with np.load(root / name / "models_and_illumination.npz") as archive:
            columns = (archive["x_m"] >= 5000.0) & (archive["x_m"] <= 12960.0)
            energy_maps[name] = archive["source_energy_per_shot"][:, columns]
    lower = min(float(np.quantile(energy, 0.01)) for energy in energy_maps.values())
    upper = max(float(np.quantile(energy, 0.99)) for energy in energy_maps.values())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, (name, energy) in zip(axes, energy_maps.items()):
        artist = ax.imshow(
            energy,
            extent=[5000.0, 12960.0, 3500.0, 500.0],
            aspect="auto",
            cmap="viridis",
            norm=LogNorm(vmin=max(lower, 1.0e-20), vmax=upper),
        )
        ax.set_title(name)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        for center_x, center_z in WINDOWS.values():
            ax.add_patch(plt.Circle((center_x, center_z), 300.0, fill=False, color="white"))
    fig.colorbar(
        artist, ax=axes, label="Accumulated source pressure squared / shot; common source scaling"
    )
    fig.savefig(root / "source_illumination_overlap.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 5), layout="constrained")
    for ax, (name, cfg) in zip(axes, configs.items()):
        ax.scatter(
            cfg["receiver_positions_m"],
            np.full(len(cfg["receiver_positions_m"]), 580.0),
            s=8,
            label="receiver",
        )
        ax.scatter(
            cfg["source_positions_m"],
            np.full(len(cfg["source_positions_m"]), 580.0),
            marker="^",
            s=22,
            label="source",
        )
        ax.axvline(5000.0, color="gray", linestyle="--")
        ax.axvline(12960.0, color="gray", linestyle="--")
        ax.set_xlim(3900.0, 14060.0)
        ax.set_ylim(560.0, 600.0)
        ax.set_title(name)
        ax.set_xlabel("x (m)")
        ax.legend(loc="upper right")
    fig.savefig(root / "acquisition_geometry.png", dpi=170)
    plt.close(fig)


def main():
    """默认只生成一组诊断，不执行反演；GEO扩域严格读取原始真值可用范围。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("GEO-A", "GEO-B", "GEO-C"), default="GEO-A")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    root = s3.ROOT / "illumination" / ("smoke" if args.smoke else "formal")
    root.mkdir(parents=True, exist_ok=True)
    if args.report:
        report(root)
    else:
        run_geometry(root, args.geometry, args.smoke, args.device)


if __name__ == "__main__":
    main()
