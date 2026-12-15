"""S3专项诊断共享函数：只读正式结果，显式保留物理速度梯度、预条件与更新。"""

import copy
import csv
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import run_sc_wsuot_marmousi_incremental as inc
from run_sc_wsuot_ablation import ScaledGrid, LateWeightedL2

small, imaging, coarse = inc.small, inc.imaging, inc.coarse
ROOT = inc.ROOT.parent / "sc_wsuot_marmousi_s3"
SOURCE = "dip_ws_duot"


def load_case(smoke=False):
    """输入smoke开关；输出SI配置及同一正式归一化的压力，冒烟取6炮64道而不重新缩放。"""
    data, config = inc.load_data(inc.ROOT)
    qc = inc.read_json(inc.ROOT / "fast_qc/summary.json")
    if smoke:
        indices = np.round(np.linspace(0, len(data["source_x"]) - 1, 6)).astype(int)
        data = subset_shots(data, indices)
        receivers = np.round(np.linspace(0, len(data["receiver_x"]) - 1, 64)).astype(int)
        data["receiver_x"] = data["receiver_x"][receivers]
        for key in ("offset_m", "stage1_mask"):
            data[key] = data[key][:, receivers]
        for high in (8, 11):
            data[f"p_{high}"] = data[f"p_{high}"][:, :, receivers]
    return data, config, qc


def subset_shots(data, indices):
    """输入炮索引；输出共享模型数组的子炮集，保持压力与观测几何一一对应。"""
    local = coarse.shard_data(data, indices)
    for high in (3, 4, 5, 8, 11):
        if f"p_{high}" in data:
            local[f"p_{high}"] = data[f"p_{high}"][indices]
    return local


def snapshot(name, data):
    """输入快照名；输出Vp(m/s)、对应频段Hz和可选冻结优化器检查点路径。"""
    folder = inc.ROOT / "runs" / SOURCE
    if name == "fine_start":
        return data[f"vp_start_{SOURCE}"].copy(), 8, None
    band = 8 if name == "band8_end" else 11
    path = folder / f"band_{band}" / "checkpoint.pt"
    state = torch.load(path, map_location="cpu")
    velocity = np.array(state["models"][-1], copy=True)
    return velocity, band, path


def cosine(first, second):
    """输入同形向量/场；输出无量纲方向余弦，任一范数为零时返回None。"""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.sum(first * second) / denominator) if denominator > 1.0e-30 else None


def relative_error(estimate, reference):
    """输入同量纲数组；输出L2相对误差，无量纲。"""
    return float(
        np.linalg.norm(np.asarray(estimate, dtype=np.float64) - reference)
        / max(np.linalg.norm(reference), 1.0e-30)
    )


def data_loss(data, config, high, device):
    """输入采样及频段；输出未改变数学定义的固定晚时增益原生L2函数与观测张量。"""
    gain = torch.as_tensor(inc.late_gain(data["t"]), device=device)
    function = LateWeightedL2(config["dt_s"], gain)
    observed = torch.as_tensor(data[f"p_{high}"], device=device)
    return function, observed


def raw_gradients(
    velocity, data, config, high, coefficient, device, segments, spatial_weights=None
):
    """输入Vp(m/s)、TV系数、设备；返回原始物理梯度分解、参数链梯度、照明及目标值。"""
    model = ScaledGrid(velocity, data["rho"], config, inc.depth_scale(config), device)
    survey = imaging.make_survey(data, config, data[f"wavelet_{high}"])
    propagator = inc.make_propagator(model, survey, device, config)
    output = propagator.forward(checkpoint_segments=segments)
    function, observed = data_loss(data, config, high, device)
    objective_data = function.forward(output["p"], observed)
    if spatial_weights is None:
        regularizer = inc.DepthTaperTV(config, coefficient)
    else:
        regularizer = inc.DepthTaperTV(config, coefficient, spatial_weights=spatial_weights)
    objective_tv = regularizer(model.vp)
    # 原传播器采用reentrant checkpoint，必须使用backward；不修改其重算/伴随实现。
    objective_data.backward(retain_graph=True)
    gradient_data = model.vp.grad.detach().clone()
    model.vp.grad = None
    model.u.grad = None
    objective_tv.backward(retain_graph=True)
    gradient_tv = model.vp.grad.detach().clone()
    model.vp.grad = None
    model.u.grad = None
    objective = objective_data + objective_tv
    objective.backward()
    gradient_total = model.vp.grad.detach().clone()
    gradient_parameter = model.u.grad.detach().clone()
    result = dict(
        data_gradient=gradient_data.detach().cpu().numpy(),
        tv_gradient=gradient_tv.detach().cpu().numpy(),
        total_gradient=gradient_total.detach().cpu().numpy(),
        parameter_gradient_raw=gradient_parameter.detach().cpu().numpy(),
        illumination=output["forward_wavefield_p"].detach().cpu().numpy(),
        data_value=float(objective_data.detach()),
        tv_value=float(objective_tv.detach()),
    )
    result["decomposition_relative_error"] = relative_error(
        result["data_gradient"] + result["tv_gradient"], result["total_gradient"]
    )
    result["chain_relative_error"] = relative_error(
        result["total_gradient"] * inc.depth_scale(config), result["parameter_gradient_raw"]
    )
    del (
        model,
        propagator,
        output,
        objective,
        gradient_data,
        gradient_tv,
        gradient_total,
        gradient_parameter,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return result


def illumination_multiplier(illumination, config, bounded=False):
    """输入源波场累计能量；输出无量纲预条件倍率，默认严格复用正式经验逆平方补偿。"""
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
    ones = np.ones_like(illumination)
    return processor.forward(config["nx"], config["nz"], 4800.0, ones, illumination)


def objective_value(velocity, data, config, high, coefficient, device, spatial_weights=None):
    """输入Vp(m/s)；独立正演返回数据与TV标量，用于核验真实更新后的目标方向。"""
    pressure = inc.predict(velocity, data, config, data[f"wavelet_{high}"], device)
    function, observed = data_loss(data, config, high, device)
    value = float(function.forward(torch.as_tensor(pressure, device=device), observed))
    velocity_tensor = torch.as_tensor(velocity, device=device)
    regularizer = (
        inc.DepthTaperTV(config, coefficient, spatial_weights=spatial_weights)
        if spatial_weights is not None
        else inc.DepthTaperTV(config, coefficient)
    )
    return dict(data=value, tv=float(regularizer(velocity_tensor)))


def optimizer_probe(
    velocity, gradients, data, config, device, checkpoint=None, coefficient=0.0, high=11
):
    """输入原始梯度及可选Adam历史；输出同一优化器状态下总/数据/TV反事实更新(m/s)和状态。"""
    multiplier = illumination_multiplier(gradients["illumination"], config)
    scale = inc.depth_scale(config)
    result = dict(illumination_multiplier=multiplier)
    saved_state = torch.load(checkpoint, map_location="cpu") if checkpoint else None
    for name in ("total", "data", "tv"):
        model = ScaledGrid(velocity, data["rho"], config, scale, device)
        if saved_state:
            model.load_state_dict(saved_state["model"])
            model.forward()
            np.testing.assert_allclose(model.vp.detach().cpu().numpy(), velocity, atol=0.001)
        optimizer = torch.optim.Adam(model.parameters(), lr=8.0)
        optimizer.register_step_post_hook(model.after_update)
        if saved_state:
            optimizer.load_state_dict(copy.deepcopy(saved_state["optimizer"]))
        gradient = gradients[f"{name}_gradient"]
        processed = (multiplier * gradient).astype(np.float32)
        model.vp.grad = torch.as_tensor(processed, device=device)
        model.u.grad = model.scale * model.vp.grad
        before = model.vp.detach().cpu().numpy().copy()
        if name == "total":
            result["optimizer_before"] = copy.deepcopy(optimizer.state_dict())
            result["parameter_gradient_processed"] = model.u.grad.detach().cpu().numpy().copy()
        optimizer.step()
        model.forward()
        after = model.vp.detach().cpu().numpy().copy()
        result[f"delta_v_{name}"] = after - before
        result[f"processed_{name}_gradient"] = processed
        if name == "total":
            result["velocity_after"] = after
            result["optimizer_after"] = copy.deepcopy(optimizer.state_dict())
            result["model_after"] = copy.deepcopy(model.state_dict())
        del model, optimizer
    # Adam记忆与投影使三种反事实更新不满足可加性；该偏差只记录，不作为失败门槛。
    result["adam_counterfactual_nonadditivity"] = relative_error(
        result["delta_v_data"] + result["delta_v_tv"], result["delta_v_total"]
    )
    return result


def regional_statistics(velocity, fields, data):
    """输入Vp与物理梯度/更新场；输出400m深度层×侧翼区域的范数比、余弦及RMSE/Bias。"""
    x, z = data["x_m"], data["z_m"]
    error = data["vp_true"] - velocity
    regions = [
        ("full", x[0], x[-1] + 1.0),
        ("left", 5000.0, 7000.0),
        ("center", 7000.0, 11000.0),
        ("right", 11000.0, 12961.0),
    ]
    records = []
    intervals = [
        (float(low), min(float(low + 400), 3501.0)) for low in np.arange(500.0, 3500.0, 400.0)
    ]
    intervals += [(2800.0, 3501.0), (3000.0, 3501.0)]
    for region, left, right in regions:
        for top, bottom in intervals:
            mask = np.ix_((z >= top) & (z < bottom), (x >= left) & (x < right))
            gd, gt, total = (
                fields[key][mask] for key in ("data_gradient", "tv_gradient", "total_gradient")
            )
            if gd.size == 0:
                continue
            row = dict(
                region=region,
                x_min_m=left,
                x_max_m=right,
                z_min_m=top,
                z_max_m=min(bottom, 3500.0),
                data_norm=float(np.linalg.norm(gd)),
                tv_norm=float(np.linalg.norm(gt)),
                tv_data_norm_ratio=float(np.linalg.norm(gt) / max(np.linalg.norm(gd), 1.0e-30)),
                cos_data_tv=cosine(gd, gt),
                cos_negative_data_error=cosine(-gd, error[mask]),
                cos_negative_tv_error=cosine(-gt, error[mask]),
                rmse_m_s=small.rms(error[mask]),
                bias_m_s=float(-error[mask].mean()),
            )
            for name in ("data", "tv", "total"):
                for prefix in ("processed_",):
                    key = f"{prefix}{name}_gradient"
                    if key in fields:
                        # ScaledGrid的物理最速下降方向含两次链式倍率；与Adam真实更新分别记录。
                        parameter_scale = fields.get(
                            "parameter_scale", inc.depth_scale({"nz": len(z)})
                        )
                        descent = -(parameter_scale**2 * fields[key])[mask]
                        row[f"cos_preconditioned_{name}_descent_error"] = cosine(
                            descent, error[mask]
                        )
                key = f"delta_v_{name}"
                if key in fields:
                    row[f"cos_adam_{name}_update_error"] = cosine(fields[key][mask], error[mask])
                    row[f"delta_v_{name}_rms_m_s"] = small.rms(fields[key][mask])
            if "processed_tv_gradient" in fields:
                row["processed_tv_data_norm_ratio"] = float(
                    np.linalg.norm(fields["processed_tv_gradient"][mask])
                    / max(np.linalg.norm(fields["processed_data_gradient"][mask]), 1.0e-30)
                )
            records.append(row)
    return records


def save_table(path, records):
    """输入分区统计记录；输出CSV/Markdown，保留物理单位与空余弦，便于复核。"""
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    columns = (
        "region",
        "z_min_m",
        "z_max_m",
        "tv_data_norm_ratio",
        "cos_data_tv",
        "cos_negative_data_error",
        "cos_negative_tv_error",
    )
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in records:
        values = [
            f"{row[key]:.5g}" if isinstance(row[key], float) else str(row[key]) for key in columns
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def gradient_plots(folder, fields, data, records):
    """输入原始/预条件梯度及实际更新；输出共同色标二维场、区域比值热图和400m分层曲线。"""
    plt = small.plt
    x, z = data["x_m"], data["z_m"]
    extent = [x[0], x[-1], z[-1], z[0]]
    groups = [
        ("raw_gradients", ["data_gradient", "tv_gradient", "total_gradient"], "objective / (m/s)"),
        (
            "processed_gradients",
            ["processed_data_gradient", "processed_tv_gradient", "processed_total_gradient"],
            "preconditioned gradient",
        ),
        ("velocity_updates", ["delta_v_data", "delta_v_tv", "delta_v_total"], "m/s"),
    ]
    for filename, keys, unit in groups:
        if not all(key in fields for key in keys):
            continue
        bound = max(float(np.quantile(abs(fields[key]), 0.99)) for key in keys)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        for ax, key in zip(axes, keys):
            artist = ax.imshow(
                fields[key], extent=extent, aspect="auto", cmap="seismic", vmin=-bound, vmax=bound
            )
            ax.set_title(key)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("z (m)")
        fig.colorbar(artist, ax=axes, label=unit)
        fig.savefig(folder / f"{filename}.png", dpi=160)
        plt.close(fig)
    ratio_map = np.zeros_like(fields["data_gradient"], dtype=np.float64)
    for zlo in np.arange(500, 3500, 400):
        for xlo in np.arange(5000, 12961, 1000):
            mask = np.ix_((z >= zlo) & (z < zlo + 400), (x >= xlo) & (x < xlo + 1000))
            ratio_map[mask] = np.linalg.norm(fields["tv_gradient"][mask]) / max(
                np.linalg.norm(fields["data_gradient"][mask]), 1.0e-30
            )
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    artist = ax.imshow(
        np.log10(np.maximum(ratio_map, 1.0e-8)),
        extent=extent,
        aspect="auto",
        cmap="magma",
        vmin=-4,
        vmax=0,
    )
    fig.colorbar(
        artist, ax=ax, label="log10 RMS(TV gradient)/RMS(data gradient); 400m x 1000m bins"
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    fig.savefig(folder / "gradient_ratio_heatmap.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), layout="constrained")
    for region in ("left", "center", "right"):
        rows = [
            row
            for row in records
            if row["region"] == region and row["z_min_m"] not in (2800.0, 3000.0)
        ]
        depth = [0.5 * (row["z_min_m"] + row["z_max_m"]) for row in rows]
        for ax, key in zip(axes, ("tv_data_norm_ratio", "cos_data_tv", "cos_negative_tv_error")):
            ax.plot([row[key] for row in rows], depth, label=region)
            ax.set_xlabel(key)
            ax.invert_yaxis() if not ax.yaxis_inverted() else None
    for ax in axes:
        ax.legend()
        ax.set_ylabel("z (m)")
    fig.savefig(folder / "depth_diagnostics.png", dpi=160)
    plt.close(fig)
    small.save_npz(folder / "gradient_ratio_heatmap.npz", ratio=ratio_map)


def freeze_check():
    """输入冻结清单；返回发生变化的历史结果路径，空列表代表历史归档保持不变。"""
    changes = []
    for filename, expected in inc.read_json(ROOT / "frozen/outputs_manifest.json").items():
        digest = hashlib.sha256()
        with Path(filename).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            changes.append(filename)
    return changes
