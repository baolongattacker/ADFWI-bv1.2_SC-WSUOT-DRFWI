"""S3数值精度审计：同一离散算子的FP32/FP64分炮梯度与实际Adam更新，不改正式精度。"""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import sc_wsuot_s3_utils as s3
from run_sc_wsuot_ablation import ScaledGrid


def gradient(velocity, data, config, device, segments, dtype):
    """输入Vp(m/s)与诊断浮点精度；输出单次原生L2反传的物理梯度和源压力平方累积。"""
    # 原pad_torchSingle内部zeros未显式给dtype；只在本诊断进程控制默认精度，原内核不修改。
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    model = ScaledGrid(velocity, data["rho"], config, s3.inc.depth_scale(config), device)
    if dtype == torch.float64:
        model = model.double()
        model.forward()
    survey = s3.imaging.make_survey(data, config, data["wavelet_11"])
    if dtype == torch.float32:
        prop = s3.inc.make_propagator(model, survey, device, config)
    else:
        # 仅使用原生传播器公开dtype接口；相同网格、方程、差分阶数、子波和吸收曲线。
        prop = s3.imaging.AcousticPropagator(model, survey, device=device, dtype=dtype)
        prop.record_velocity = False
        prop.boundary_condition(vmax=4800.0)
        length = (config["nabc"] - 1) * config["dx_m"]
        old_peak = -3.0 * 4800.0 * math.log(1.0e-6) / (2.0 * length)
        new_peak = (
            -(config["pml_power"] + 1.0)
            * 4800.0
            * math.log(config["pml_reflection"])
            / (2.0 * length)
        )
        prop.damp = (prop.damp / old_peak).clamp(0.0, 1.0).pow(config["pml_power"] / 2.0) * new_peak
    output = prop.forward(checkpoint_segments=segments)
    function, observed = s3.data_loss(data, config, 11, device)
    observed = observed.to(dtype)
    function.gain = function.gain.to(dtype)
    value = function.forward(output["p"], observed)
    value.backward()
    arrays = (
        model.vp.grad.detach().cpu().numpy().copy(),
        output["forward_wavefield_p"].detach().cpu().numpy().copy(),
    )
    del model, prop, output, value
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_default_dtype(previous_dtype)
    return arrays


def tv_gradient(velocity, config, coefficient, weights, dtype):
    """输入同一TV系数/冻结空间权；输出指定精度的完整物理Vp正则梯度。"""
    tensor = torch.tensor(velocity, dtype=dtype, requires_grad=True)
    value = s3.inc.DepthTaperTV(config, coefficient, spatial_weights=weights)(tensor)
    value.backward()
    return tensor.grad.numpy().copy()


def adam_update(velocity, data, config, gradient_physical, multiplier, bounded, device, dtype):
    """输入物理梯度与预条件；返回同一Adam配置的一步真实Vp变化(m/s)，不改正式优化器。"""
    scale = np.ones((config["nz"], 1), dtype="float32") if bounded else s3.inc.depth_scale(config)
    model = ScaledGrid(velocity, data["rho"], config, scale, device)
    if dtype == torch.float64:
        model = model.double()
        model.forward()
    optimizer = torch.optim.Adam(model.parameters(), lr=5.4)
    optimizer.register_step_post_hook(model.after_update)
    before = model.vp.detach().cpu().numpy().copy()
    model.vp.grad = torch.as_tensor(gradient_physical * multiplier, dtype=dtype, device=device)
    model.u.grad = model.scale * model.vp.grad
    optimizer.step()
    model.forward()
    return model.vp.detach().cpu().numpy().copy() - before


def canonical_fp32(data, config, qc, velocity, adaptive, device, rank, segments):
    """输入两侧两炮；固定每炮FP32伴随计算，以FP64求和，核验相同数值路径的单/双卡更新。"""
    subset = s3.subset_shots(data, np.array([0, len(data["source_x"]) - 1]))
    if rank == 0:
        full_gradient = np.zeros_like(velocity, dtype="float64")
        full_energy = np.zeros_like(velocity, dtype="float64")
        for shot in (0, 1):
            gd, energy = gradient(
                velocity,
                s3.subset_shots(subset, np.array([shot])),
                config,
                device,
                segments,
                torch.float32,
            )
            full_gradient += gd
            full_energy += energy
    gd, energy = gradient(
        velocity, s3.subset_shots(subset, np.array([rank])), config, device, segments, torch.float32
    )
    summed = torch.as_tensor(gd.astype("float64"), device=device)
    summed_energy = torch.as_tensor(energy.astype("float64"), device=device)
    dist.all_reduce(summed)
    dist.all_reduce(summed_energy)
    result = None
    if rank == 0:
        estimate = summed.cpu().numpy()
        illumination = summed_energy.cpu().numpy()
        result = dict(
            raw_gradient_relative_error=s3.relative_error(estimate, full_gradient),
            illumination_relative_error=s3.relative_error(illumination, full_energy),
            policies={},
        )
        arrays = dict(single_data=full_gradient, split_data=estimate)
        for adaptive_flag in (False, True):
            tv = tv_gradient(
                velocity,
                config,
                qc["tv_weights"]["11"]["final_weight"],
                adaptive if adaptive_flag else None,
                torch.float32,
            )
            for bounded in (False, True):
                name = ("adaptive_" if adaptive_flag else "") + (
                    "bounded" if bounded else "current"
                )
                multiplier_single = s3.illumination_multiplier(full_energy, config, bounded)
                multiplier_split = s3.illumination_multiplier(illumination, config, bounded)
                first = adam_update(
                    velocity,
                    data,
                    config,
                    full_gradient + tv,
                    multiplier_single,
                    bounded,
                    device,
                    torch.float32,
                )
                second = adam_update(
                    velocity,
                    data,
                    config,
                    estimate + tv,
                    multiplier_split,
                    bounded,
                    device,
                    torch.float32,
                )
                result["policies"][name] = dict(
                    update_relative_error=s3.relative_error(second, first),
                    rms_difference_m_s=s3.small.rms(second - first),
                    max_difference_m_s=float(abs(second - first).max()),
                )
                arrays[f"{name}_single_update"] = first
                arrays[f"{name}_split_update"] = second
        result["passed"] = (
            result["raw_gradient_relative_error"] < 1.0e-5
            and result["illumination_relative_error"] < 1.0e-5
            and all(v["update_relative_error"] < 1.0e-5 for v in result["policies"].values())
        )
        s3.small.save_npz(s3.ROOT / "consistency/ddp_canonical_fp32_arrays.npz", **arrays)
        s3.small.save_json(s3.ROOT / "consistency/ddp_canonical_fp32.json", result)
        print("canonical_fp32", result, flush=True)
    s3.coarse.dist_barrier()
    return result


def run(segments=12):
    """两卡诊断：梯度相对门槛FP32=1e-5/FP64=1e-10；另以m/s和有效更新相对量核验FP32更新。"""
    torch.set_num_threads(4)
    rank, world, device = s3.coarse.init_distributed("cuda:0")
    if world != 2:
        raise RuntimeError("精度审计需要torchrun两进程")
    data, config, qc = s3.load_case(True)
    velocity, _, _ = s3.snapshot("band8_end", data)
    with np.load(s3.ROOT / "calibration/smoke/weights.npz") as archive:
        adaptive = archive["spatial_weights"]
    folder = s3.ROOT / "consistency"
    folder.mkdir(exist_ok=True)
    measurements = {}
    arrays = {}
    previous_file = folder / "ddp_mixed_precision_rejected.json"
    if previous_file.is_file():
        previous = s3.inc.read_json(previous_file)
        measurements["fp32"] = previous["measurements"]["fp32"]
    for label, dtype in [("fp32", torch.float32), ("fp64", torch.float64)]:
        if label in measurements:
            continue
        if rank == 0:
            full_gradient, full_energy = gradient(velocity, data, config, device, segments, dtype)
        indices = np.arange(rank, len(data["source_x"]), 2)
        local_gradient, local_energy = gradient(
            velocity, s3.subset_shots(data, indices), config, device, segments, dtype
        )
        gradient_tensor = torch.as_tensor(local_gradient, device=device)
        energy_tensor = torch.as_tensor(local_energy, device=device)
        dist.all_reduce(gradient_tensor)
        dist.all_reduce(energy_tensor)
        if rank == 0:
            summed = gradient_tensor.cpu().numpy()
            energy = energy_tensor.cpu().numpy()
            result = dict(
                raw_gradient=s3.relative_error(summed, full_gradient),
                illumination=s3.relative_error(energy, full_energy),
                policies={},
            )
            arrays[f"{label}_single_data_gradient"] = full_gradient
            arrays[f"{label}_split_data_gradient"] = summed
            for adaptive_flag in (False, True):
                tv = tv_gradient(
                    velocity,
                    config,
                    qc["tv_weights"]["11"]["final_weight"],
                    adaptive if adaptive_flag else None,
                    dtype,
                )
                for bounded in (False, True):
                    name = ("adaptive_" if adaptive_flag else "") + (
                        "bounded" if bounded else "current"
                    )
                    updates = []
                    processed = []
                    for gd, illum in ((full_gradient, full_energy), (summed, energy)):
                        multiplier = s3.illumination_multiplier(illum, config, bounded)
                        physical = gd + tv
                        updates.append(
                            adam_update(
                                velocity, data, config, physical, multiplier, bounded, device, dtype
                            )
                        )
                        processed.append(
                            (physical * multiplier).astype(
                                "float64" if label == "fp64" else "float32"
                            )
                        )
                    difference = updates[1] - updates[0]
                    significant = (abs(updates[0]) > 0.1) & (abs(updates[1]) > 0.1)
                    mismatch = int(
                        np.sum((np.sign(updates[0]) != np.sign(updates[1])) & significant)
                    )
                    result["policies"][name] = dict(
                        processed_gradient_relative_error=s3.relative_error(
                            processed[1], processed[0]
                        ),
                        update_relative_error=s3.relative_error(updates[1], updates[0]),
                        update_difference_rms_m_s=s3.small.rms(difference),
                        update_difference_max_m_s=float(abs(difference).max()),
                        significant_update_sign_mismatches=mismatch,
                        single_update_rms_m_s=s3.small.rms(updates[0]),
                    )
                    arrays[f"{label}_{name}_single_update"] = updates[0]
                    arrays[f"{label}_{name}_split_update"] = updates[1]
            measurements[label] = result
            s3.small.save_json(folder / "ddp_precision_progress.json", measurements)
            print(label, result, flush=True)
        s3.coarse.dist_barrier()
    canonical = canonical_fp32(data, config, qc, velocity, adaptive, device, rank, segments)
    if rank == 0:
        p32, p64 = measurements["fp32"], measurements["fp64"]
        # FP32的参数更新包含接近零梯度的Adam归一化与Vp相减量化，不以单一相对步长误差充当伴随误差。
        gates = dict(
            fp32_raw_and_processed_gradients=p32["raw_gradient"] < 1.0e-5
            and p32["illumination"] < 1.0e-5
            and all(
                p["processed_gradient_relative_error"] < 1.0e-5 for p in p32["policies"].values()
            ),
            fp64_raw_and_processed_gradients=p64["raw_gradient"] < 1.0e-10
            and p64["illumination"] < 1.0e-10
            and all(
                p["processed_gradient_relative_error"] < 1.0e-10 for p in p64["policies"].values()
            ),
            fp64_actual_update=all(
                p["update_relative_error"] < 1.0e-8 for p in p64["policies"].values()
            ),
            fixed_shot_fp32_actual_update=canonical["passed"],
        )
        native_dimensional = all(
            p["update_difference_rms_m_s"] < 0.005
            and p["update_difference_max_m_s"] < 0.05
            and p["update_relative_error"] < 1.0e-3
            and p["significant_update_sign_mismatches"] == 0
            for p in p32["policies"].values()
        )
        summary = dict(
            measurements=measurements,
            gates=gates,
            passed=all(gates.values()),
            canonical_fp32=canonical,
            native_batched_fp32_update_within_probe_limits=native_dimensional,
            native_batched_fp32_step_certified=False,
            thresholds=dict(
                fp32_gradient_relative=1.0e-5,
                fp64_gradient_relative=1.0e-10,
                fp64_update_relative=1.0e-8,
                fp32_update_rms_difference_m_s=0.005,
                fp32_update_max_difference_m_s=0.05,
                fp32_update_relative=0.001,
                significant_update_sign_threshold_m_s=0.1,
            ),
            meaning="FP64 and fixed-shot FP32 are diagnostics only. Formal runs keep original single-GPU full-batch FP32. Native FP32 batched-vs-sharded Adam update equality is not certified.",
            reduction="raw physical data gradients and source energy SUM before preconditioning; TV global once",
        )
        s3.small.save_npz(folder / "ddp_precision_arrays.npz", **arrays)
        s3.small.save_json(folder / "ddp.json", summary)
        print(summary, flush=True)
        if not summary["passed"]:
            raise RuntimeError("双精度/实际速度量纲审计未通过")
    s3.coarse.dist_barrier()
    s3.coarse.cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-segments", type=int, default=12)
    run(parser.parse_args().checkpoint_segments)
