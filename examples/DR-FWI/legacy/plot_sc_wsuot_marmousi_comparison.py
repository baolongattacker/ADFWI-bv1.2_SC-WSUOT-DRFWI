"""只读已有 HD / incremental / S3 数组，统一重绘效果图，不调用反演或旧 report。

运行：python examples/DR-FWI/plot_sc_wsuot_marmousi_comparison.py
原图保存到各结果目录 logs/plot_standardization/<时间戳>/，标准见 plot_standards.json。
旧入口被实验配方记录 SHA256，故保留原入口和历史指标、校验文件不变。
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_ROOT = Path(__file__).resolve().parent / "data"
VP_LIMITS = (1400., 4800.)
# 两模型均受同一速度边界约束，差值的完整物理范围为 ±(4800-1400) m/s。
ERROR_LIMIT = VP_LIMITS[1] - VP_LIMITS[0]
RMSE_LIMIT = 1400.  # 已存 HD / incremental 全部逐轮曲线的最大值约 1341 m/s。
CENTER_X = (7000., 11000.)
DEPTH_BANDS = ((500., 1500.), (1500., 2500.), (2500., 3500.), (3000., 3500.))
SOURCES = ("dip_l2", "dip_ws_duot", "initial")
VP_TICKS = (1400, 2000, 3000, 4000, 4800)
ERROR_TICKS = (-3400, -2000, 0, 2000, 3400)


def sha256(path):
    """输入文件路径；输出 SHA256，用于确认重绘未修改科研输入。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_arrays(path, keys, inputs):
    """输入 NPZ、键名和溯源字典；仅返回指定数组，保留原单位及维度，不加载炮集。"""
    inputs[str(path.resolve())] = sha256(path)
    with np.load(path) as archive:
        return {key: archive[key] for key in keys}


def check_range(values, low, high, label):
    """输入数值及同单位上下界；拒绝非有限值及未标明的色标截断。"""
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: 存在非有限值")
    if np.min(values) < low - .01 or np.max(values) > high + .01:
        raise ValueError(f"{label}: 超出统一范围 [{low}, {high}]，请显式修订统一标准")


def model_data(root, inputs):
    """输入结果目录；输出 SI 单位真值/初模 [nz,nx] 及节点坐标 [m]。"""
    path = root / "data.npz"
    with np.load(path) as archive:
        keys = [k for k in archive.files if k.startswith("vp_") or k in ("x_m", "z_m")]
    return load_arrays(path, keys, inputs)


def pixel_extent(x, z):
    """输入均匀节点坐标 m；返回像素外边界，令图中每个像素中心对应实际网格节点。"""
    dx, dz = float(x[1] - x[0]), float(z[1] - z[0])
    np.testing.assert_allclose(np.diff(x), dx)
    np.testing.assert_allclose(np.diff(z), dz)
    return (x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2)


def save_figure(fig, root, filename, backup, outputs):
    """输入图及输出位置；先备份原图，再以统一 DPI 保存，登记输出路径。"""
    path = root / filename
    if path.exists():
        shutil.copy2(path, backup / filename)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    outputs.append(filename)


def velocity_maps(cases, data, root, backup, outputs, full_name="velocity_comparison.png"):
    """输入同网格速度 [nz,nx], m/s；输出全区与固定深部窗的速度及估计减真值误差图。"""
    x, z, truth = data["x_m"], data["z_m"], data["vp_true"]
    for label, velocity in cases:
        if velocity.shape != truth.shape:
            raise ValueError(f"{label}: 模型形状不匹配")
        check_range(velocity, *VP_LIMITS, label)
        check_range(velocity - truth, -ERROR_LIMIT, ERROR_LIMIT, label + " error")
    for filename, zoom in ((full_name, False), ("deep_zoom_comparison.png", True)):
        rows = (z >= 2000.) & (z <= 3500.) if zoom else np.ones(z.size, dtype=bool)
        cols = (x >= 6000.) & (x <= 12000.) if zoom else np.ones(x.size, dtype=bool)
        mask = np.ix_(rows, cols)
        extent = pixel_extent(x[cols], z[rows])
        fig, axes = plt.subplots(2, len(cases), figsize=(3.5 * len(cases), 5.4),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        for col, (label, velocity) in enumerate(cases):
            v = axes[0, col].imshow(velocity[mask], extent=extent, vmin=VP_LIMITS[0],
                                    vmax=VP_LIMITS[1], cmap="viridis", aspect="equal", interpolation="nearest")
            e = axes[1, col].imshow((velocity - truth)[mask], extent=extent,
                                    vmin=-ERROR_LIMIT, vmax=ERROR_LIMIT, cmap="RdBu_r",
                                    aspect="equal", interpolation="nearest")
            axes[0, col].set_title(label, fontsize=9)
            axes[1, col].set_xlabel("Distance (m)")
        axes[0, 0].set_ylabel("Depth (m)")
        axes[1, 0].set_ylabel("Depth (m)")
        fig.colorbar(v, ax=axes[0].tolist(), ticks=VP_TICKS, label="Vp (m/s)")
        fig.colorbar(e, ax=axes[1].tolist(), ticks=ERROR_TICKS, label="Vp estimate - true (m/s)")
        save_figure(fig, root, filename, backup, outputs)


def line_style(label):
    """输入模型标签；返回统一线型，真值为黑色、L2 为蓝色、WS 为橙色。"""
    if label.startswith("True"):
        return dict(color="black", linewidth=1.8)
    if label.startswith(("HD from", "Incremental")):
        color = "C0" if "dip_l2" in label else ("C1" if "dip_ws_duot" in label else "C2")
        return dict(color=color, linewidth=1.3)
    return dict(linestyle="--", linewidth=1.)


def profiles(cases, data, root, backup, outputs):
    """输入速度 m/s、坐标 m；两组均绘制中心区中位数及 x=8/9/10 km 单列剖面。"""
    x, z = data["x_m"], data["z_m"]
    center = (x >= CENTER_X[0]) & (x < CENTER_X[1])
    fig, axes = plt.subplots(1, 4, figsize=(16., 5.), sharey=True, layout="constrained")
    for label, velocity in cases:
        axes[0].plot(np.median(velocity[:, center], axis=1), z, label=label, **line_style(label))
        for ax, location in zip(axes[1:], (8000., 9000., 10000.)):
            column = int(np.argmin(abs(x - location)))
            ax.plot(velocity[:, column], z, label=label, **line_style(label))
            ax.set_title(f"x = {x[column]:g} m")
    axes[0].set_title("Median: 7000 <= x < 11000 m")
    axes[0].set_ylabel("Depth (m)")
    axes[0].set_ylim(z[-1], z[0])
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.set(xlabel="Vp (m/s)", xlim=VP_LIMITS)
        ax.grid(alpha=.2)
    save_figure(fig, root, "center_profiles.png", backup, outputs)


def depth_histories(data, config, root, inputs):
    """输入归档；按真实 update 编号计算中心区各物理深度窗 RMSE，返回 m/s 曲线及初始点。"""
    x, z, truth = data["x_m"], data["z_m"], data["vp_true"]
    center = (x >= CENTER_X[0]) & (x < CENTER_X[1])
    curves = {}
    for source in SOURCES:
        if not (root / "runs" / source / "final.npz").is_file():
            continue
        updates = [0]
        errors = []
        # 每个频段保存的是更新后的模型；初始点单独取同一 fine-grid 初模。
        initial = data[f"vp_start_{source}"][:, center].astype(np.float64) - truth[:, center]
        errors.append(initial[None])
        for high, _ in config["schedule"]:
            path = root / "runs" / source / f"band_{high}" / "history.npz"
            if not path.is_file():
                continue
            history = load_arrays(path, ("update", "vp_m_s"), inputs)
            updates.extend(history["update"].tolist())
            errors.append(history["vp_m_s"][:, :, center].astype(np.float64) - truth[:, center])
        error = np.concatenate(errors)
        updates = np.asarray(updates)
        if np.any(np.diff(updates) <= 0) or error.shape[0] != len(updates):
            raise ValueError(f"{root.name}/{source}: 历史编号与模型不匹配")
        curves[source] = (updates, [])
        for low, high in DEPTH_BANDS:
            # 仅最深端包含 3500 m 节点；内部边界归入下一个深度窗，避免重叠。
            rows = (z >= low) & ((z <= high) if high == 3500. else (z < high))
            rmse = np.sqrt(np.mean(error[:, rows] ** 2, axis=(1, 2)))
            check_range(rmse, 0., RMSE_LIMIT, source + " history RMSE")
            curves[source][1].append(rmse)
    return curves


def rmse_history(curves, root, backup, outputs, max_update):
    """输入真实迭代编号和中心 RMSE[m/s]；统一四个深度窗、坐标范围，保留实际预算。"""
    fig, axes = plt.subplots(1, 4, figsize=(16., 4.), sharex=True, sharey=True, layout="constrained")
    for source, (updates, errors) in curves.items():
        for ax, values in zip(axes, errors):
            ax.plot(updates, values, label=source, color=f"C{SOURCES.index(source)}")
    for ax, (low, high) in zip(axes, DEPTH_BANDS):
        ax.set(title=f"{low:g}–{high:g} m", xlabel="Fine-grid update (actual)",
               xlim=(0, max_update), ylim=(0, RMSE_LIMIT))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Center Vp RMSE (m/s)")
    axes[0].legend(fontsize=8)
    save_figure(fig, root, "depth_rmse_history.png", backup, outputs)


def s3_error_maps(data, root, backup, outputs, inputs):
    """输入 S3 已存误差及区域指标；统一低/高波数误差色标及区域 RMSE/偏差上限。"""
    cases = sorted(root.glob("case_*/final.npz"))
    fig, axes = plt.subplots(2, len(cases), figsize=(3.5 * len(cases), 5.4),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    extent = pixel_extent(data["x_m"], data["z_m"])
    for col, path in enumerate(cases):
        errors = load_arrays(path.parent / "wavenumber_error.npz", ("low_error", "high_error"), inputs)
        for row, key in enumerate(("low_error", "high_error")):
            check_range(errors[key], -ERROR_LIMIT, ERROR_LIMIT, str(path.parent) + key)
            artist = axes[row, col].imshow(errors[key], extent=extent, aspect="equal",
                                           interpolation="nearest", cmap="RdBu_r",
                                           vmin=-ERROR_LIMIT, vmax=ERROR_LIMIT)
            suffix = "\nlow k: wavelength >= 800 m" if row == 0 else "\nhigh k: wavelength < 800 m"
            axes[row, col].set_title(path.parent.name + suffix, fontsize=9)
            axes[row, col].set_xlabel("Distance (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)")
    fig.colorbar(artist, ax=axes.ravel().tolist(), ticks=ERROR_TICKS, label="Vp error component (m/s)")
    save_figure(fig, root, "low_high_wavenumber_error.png", backup, outputs)

    path = root / "summary.json"
    inputs[str(path.resolve())] = sha256(path)
    summary = json.loads(path.read_text())
    fig, axes = plt.subplots(2, len(cases), figsize=(3.5 * len(cases), 5.4),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    x_edges = np.r_[np.arange(5000., 12960., 1000.), 12960.]
    z_edges = np.r_[np.arange(500., 3500., 400.), 3500.]
    for col, path in enumerate(cases):
        key = path.parent.name[5:]
        records = summary[key]["regional_errors"]
        for row, metric in enumerate(("rmse_m_s", "bias_m_s")):
            values = np.array([record[metric] for record in records]).reshape(8, 8)
            bound = RMSE_LIMIT if row == 0 else ERROR_LIMIT
            check_range(values, 0. if row == 0 else -bound, bound, key + metric)
            artist = axes[row, col].pcolormesh(x_edges, z_edges, values,
                                              vmin=0. if row == 0 else -bound, vmax=bound,
                                              cmap="magma" if row == 0 else "RdBu_r", shading="flat")
            axes[row, col].set(xlim=(x_edges[0], x_edges[-1]), ylim=(z_edges[-1], z_edges[0]), aspect="equal")
            axes[row, col].set_xlabel("Distance (m)")
            if row == 0:
                rmse_artist = artist
        axes[0, col].set_title(key)
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)")
    fig.colorbar(rmse_artist, ax=axes[0].tolist(), label="Regional RMSE (m/s)")
    fig.colorbar(artist, ax=axes[1].tolist(), ticks=ERROR_TICKS, label="Regional mean estimate - true (m/s)")
    save_figure(fig, root, "regional_rmse_bias.png", backup, outputs)


def main():
    """只读已完成的正式结果，生成统一图与输入指纹记录；无需 GPU、反演环境导入或新依赖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    base = args.data_root.resolve()
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    inputs, groups = {}, []
    hd_root, inc_root = [base / f"sc_wsuot_marmousi_{kind}" for kind in ("hd", "incremental")]
    hd, inc = model_data(hd_root, inputs), model_data(inc_root, inputs)
    for key in ("vp_true", "x_m", "z_m"):
        np.testing.assert_array_equal(hd[key], inc[key], err_msg=f"两组 {key} 不一致，不能直接比较")
    for root, data in ((hd_root, hd), (inc_root, inc)):
        path = root / "config.json"
        inputs[str(path)] = sha256(path)
        config = json.loads(path.read_text())
        if config["smoke"]:
            raise ValueError("本入口仅绘制正式结果")
        if list(config["center_x_m"]) != list(CENTER_X):
            raise ValueError("历史配置中心区与统一口径不符")
        if root == hd_root:
            cases = [("True 20m", data["vp_true"]), ("40m Stage1 WS interpolated", data["vp_start_dip_ws_duot"]),
                     ("40m Stage2 interpolated", data["vp_40_stage2"])]
        else:
            previous = load_arrays(hd_root / "runs/dip_ws_duot/final.npz", ("vp",), inputs)["vp"]
            cases = [("True 20m", data["vp_true"]), ("40m Stage2 WS", data["vp_start_dip_ws_duot"]),
                     ("Previous HD WS", previous)]
        for source in SOURCES:
            path = root / "runs" / source / "final.npz"
            if path.is_file():
                velocity = load_arrays(path, ("vp",), inputs)["vp"]
                cases.append((("HD from " if root == hd_root else "Incremental ") + source, velocity))
        curves = depth_histories(data, config, root, inputs)
        groups.append((root, data, cases, curves))
    max_update = max(int(curve[0][-1]) for _, _, _, curves in groups for curve in curves.values())
    protected = {}
    for root in (hd_root, inc_root, base / "sc_wsuot_marmousi_s3/short_runs/formal"):
        for name in ("metrics_table.md", "summary.json", "validation.json"):
            path = root / name
            if path.is_file():
                protected[str(path)] = sha256(path)
    written = []
    for root, data, cases, curves in groups:
        backup = root / "logs/plot_standardization" / stamp
        backup.mkdir(parents=True, exist_ok=False)
        outputs = []
        velocity_maps(cases, data, root, backup, outputs)
        profiles(cases, data, root, backup, outputs)
        rmse_history(curves, root, backup, outputs, max_update)
        written.append((root, backup, outputs))
    s3_root = base / "sc_wsuot_marmousi_s3/short_runs/formal"
    paths = sorted(s3_root.glob("case_*/final.npz"))
    if paths:
        if len(paths) != 5:
            raise ValueError("S3 五组结果不完整")
        # 共同初模从已保存的 band8 最后一步读取，与原报告 checkpoint 的来源相同。
        history = load_arrays(inc_root / "runs/dip_ws_duot/band_8/history.npz", ("vp_m_s",), inputs)
        cases = [("True 20m", inc["vp_true"]), ("Common start", history["vp_m_s"][-1])]
        for path in paths:
            cases.append((path.parent.name, load_arrays(path, ("vp",), inputs)["vp"]))
        backup = s3_root / "logs/plot_standardization" / stamp
        backup.mkdir(parents=True, exist_ok=False)
        outputs = []
        velocity_maps(cases, inc, s3_root, backup, outputs, "velocity_error_comparison.png")
        s3_error_maps(inc, s3_root, backup, outputs, inputs)
        written.append((s3_root, backup, outputs))
    for filename, expected in {**inputs, **protected}.items():
        if sha256(Path(filename)) != expected:
            raise RuntimeError(f"重绘期间科研输入发生变化：{filename}")
    standards = dict(velocity_limits_m_s=VP_LIMITS, velocity_cmap="viridis",
                     residual_definition="estimate - true", residual_limits_m_s=[-ERROR_LIMIT, ERROR_LIMIT],
                     residual_cmap="RdBu_r", interpolation="nearest", map_aspect="equal",
                     pixel_extent="node coordinates +/- half cell", center_x_m=CENTER_X,
                     center_right_endpoint="excluded", depth_bands_m=DEPTH_BANDS,
                     depth_upper_endpoint="excluded except 3500 m", deep_zoom_x_m=[6000, 12000],
                     deep_zoom_z_m=[2000, 3500], rmse_limits_m_s=[0, RMSE_LIMIT],
                     fine_update_limits=[0, max_update], dpi=180,
                     history_note="actual saved update numbers, includes update 0; unequal budgets remain unequal",
                     comparison_note="HD/incremental/S3 have different experimental conditions; common plotting is not a controlled ablation",
                     unchanged_diagnostics="gradient/illumination/update figures have different quantities and retain their own scales",
                     plot_driver_sha256=sha256(Path(__file__)), input_sha256=inputs,
                     protected_archive_sha256=protected, inputs_and_archives_unchanged=True)
    for root, backup, outputs in written:
        path = root / "plot_standards.json"
        if path.exists():
            shutil.copy2(path, backup / path.name)
        record = dict(standards, figures=outputs, original_figures_backup=str(backup))
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        print(f"{root}: 重绘 {len(outputs)} 张；原图备份 {backup}", flush=True)


if __name__ == "__main__":
    main()
