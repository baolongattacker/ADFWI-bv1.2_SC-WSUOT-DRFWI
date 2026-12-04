"""S3-1：冻结Incremental结果的TV/数据梯度、Adam实际更新及Stage1 DIP链式诊断。"""

import argparse
import copy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import sc_wsuot_s3_utils as s3
from run_sc_wsuot_wide import make_network

inc, small, coarse, imaging = s3.inc, s3.small, s3.coarse, s3.imaging


def diagnose(root, snapshot_name, smoke, device, segments):
    """输入快照和模式；提取原始梯度及同一Adam历史下的实际/反事实更新，输出物理分区诊断。"""
    data, config, qc = s3.load_case(smoke)
    velocity, high, checkpoint = s3.snapshot(snapshot_name, data)
    folder = root / snapshot_name
    folder.mkdir(parents=True, exist_ok=True)
    recipe = dict(
        snapshot=snapshot_name,
        smoke=smoke,
        band_hz=high,
        checkpoint=str(checkpoint),
        inputs=inc.fingerprint(
            [inc.ROOT / "data.npz", inc.ROOT / "config.json", Path(__file__), Path(s3.__file__)]
        ),
        checkpoint_segments=segments,
        tv_coefficient=qc["tv_weights"][str(high)]["final_weight"],
    )
    from run_sc_wsuot_wide import validate_recipe

    validate_recipe(folder / "recipe.json", recipe)
    if (folder / "summary.json").is_file():
        return
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    gradients = s3.raw_gradients(
        velocity, data, config, high, recipe["tv_coefficient"], device, segments
    )
    probe = s3.optimizer_probe(
        velocity, gradients, data, config, device, checkpoint, recipe["tv_coefficient"], high
    )
    arrays = {key: value for key, value in gradients.items() if isinstance(value, np.ndarray)}
    arrays.update({key: value for key, value in probe.items() if isinstance(value, np.ndarray)})
    arrays.update(
        velocity_before=velocity,
        velocity_error=data["vp_true"] - velocity,
        descent_data_physical=-inc.depth_scale(config) ** 2 * arrays["processed_data_gradient"],
        descent_tv_physical=-inc.depth_scale(config) ** 2 * arrays["processed_tv_gradient"],
    )
    small.save_npz(folder / "gradients_and_updates.npz", **arrays)
    torch.save(
        {key: probe[key] for key in ("optimizer_before", "optimizer_after", "model_after")},
        folder / "optimizer_probe.pt",
    )
    after = s3.objective_value(
        probe["velocity_after"], data, config, high, recipe["tv_coefficient"], device
    )
    records = s3.regional_statistics(velocity, arrays, data)
    s3.save_table(folder / "layer_statistics", records)
    s3.gradient_plots(folder, arrays, data, records)
    summary = {key: value for key, value in gradients.items() if not isinstance(value, np.ndarray)}
    summary.update(
        snapshot=snapshot_name,
        band_hz=high,
        smoke=smoke,
        parameterization="ScaledGrid; no DIP parameters in fine Stage2",
        objective_before=gradients["data_value"] + gradients["tv_value"],
        objective_after=after["data"] + after["tv"],
        raw_gradient_dot_actual_update=float(
            np.sum(arrays["total_gradient"].astype("float64") * arrays["delta_v_total"])
        ),
        adam_counterfactual_nonadditivity=probe["adam_counterfactual_nonadditivity"],
        illumination_multiplier_range=[
            float(arrays["illumination_multiplier"].min()),
            float(arrays["illumination_multiplier"].max()),
        ],
        seconds=time.perf_counter() - begin,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        explanation="Adam component probes share the same moments; component updates are not additive.",
        historical_outputs_unchanged=not s3.freeze_check(),
    )
    if (
        summary["decomposition_relative_error"] >= 1.0e-5
        or summary["chain_relative_error"] >= 1.0e-5
    ):
        raise RuntimeError("梯度分解或参数链式法则未通过")
    small.save_json(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def batch_qc(root, device, segments):
    """输入设备；比较同6炮整批/两批/两卡求和，TV只计一次，原生逐批重复TV另行报告。"""
    data, config, qc = s3.load_case(True)
    velocity, _, _ = s3.snapshot("band8_end", data)
    coefficient = qc["tv_weights"]["11"]["final_weight"]
    full = s3.raw_gradients(velocity, data, config, 11, coefficient, device, segments)
    sums = np.zeros_like(full["data_gradient"])
    illumination = np.zeros_like(full["illumination"])
    value = 0.0
    for indices in np.array_split(np.arange(len(data["source_x"])), 2):
        local = s3.subset_shots(data, indices)
        part = s3.raw_gradients(velocity, local, config, 11, 0.0, device, segments)
        sums += part["data_gradient"]
        illumination += part["illumination"]
        value += part["data_value"]
    errors = dict(
        data_gradient=s3.relative_error(sums, full["data_gradient"]),
        illumination=s3.relative_error(illumination, full["illumination"]),
        total_gradient=s3.relative_error(sums + full["tv_gradient"], full["total_gradient"]),
        data_loss=abs(value - full["data_value"]) / max(abs(full["data_value"]), 1.0e-30),
    )
    summary = dict(
        errors=errors,
        passed=all(value < 1.0e-5 for value in errors.values()),
        shot_reduction="SUM over physical shots, no batch mean; one global TV term per optimizer update",
        native_behavior="AcousticFWI.forward adds full TV in each batch; native smaller batch_size multiplies TV by number of batches.",
        native_two_batch_tv_relative_error=s3.relative_error(
            sums + 2 * full["tv_gradient"], full["total_gradient"]
        ),
    )
    small.save_json(root / "batch_consistency.json", summary)
    small.save_npz(
        root / "batch_gradients.npz",
        full_data=full["data_gradient"],
        split_data=sums,
        unit_global_tv=full["tv_gradient"],
    )
    print(summary, flush=True)
    if not summary["passed"]:
        raise RuntimeError("炮批次一致性失败")


def dip_probe(root, device, segments, smoke):
    """输入冻结40m Stage1网络及Adam状态；验证Vp梯度到CNN参数梯度的VJP、方向导数和真实更新。"""
    data, config = coarse.load_data(coarse.ROOT)
    indices = (
        np.round(np.linspace(0, len(data["source_x"]) - 1, 6)).astype(int)
        if smoke
        else np.arange(len(data["source_x"]))
    )
    local = s3.subset_shots(data, indices)
    mask = local["stage1_mask"]
    path = coarse.ROOT / "stage1/dip_ws_duot/checkpoint.pt"
    state = torch.load(path, map_location="cpu")
    network = make_network(data["vp_init"].shape, device)
    model = imaging.make_model(
        data["vp_init"], data["rho"], config, device, network=network, trainable=True
    )
    model.load_state_dict(state["model"])
    model.forward()
    model.vp.retain_grad()
    before = model.vp.detach().cpu().numpy().copy()
    survey = imaging.make_survey(local, config, data["wavelet_3"])
    prop = coarse.make_fast_propagator(model, survey, device, config)
    loss_fn = imaging.Misfit_WS_dUOT(
        config["dt_s"],
        **config["ws_duot"],
        cache_observed=True,
        trace_mask=torch.as_tensor(mask, device=device),
    )
    output = prop.forward(checkpoint_segments=segments)
    # AcousticPropagator.forward会再次model.forward并重建非叶Vp，须在实际传播后保留当前张量梯度。
    model.vp.retain_grad()
    mask_tensor = torch.as_tensor(mask[:, None, :], device=device)
    loss = loss_fn.forward(
        output["p"] * mask_tensor, torch.as_tensor(local["p_3"], device=device) * mask_tensor
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    loss.backward(retain_graph=True)
    physical = model.vp.grad.detach().clone()
    direct = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in parameters
    ]
    chained = torch.autograd.grad(
        model.vp, parameters, grad_outputs=physical.detach(), allow_unused=True
    )
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    records = []
    for name, first, second in zip(names, direct, chained):
        if first is not None:
            records.append(
                dict(
                    parameter=name,
                    norm=float(first.norm()),
                    relative_error=s3.relative_error(
                        first.detach().cpu().numpy(), second.detach().cpu().numpy()
                    ),
                )
            )
    optimizer = torch.optim.Adam(model.parameters(), lr=state["optimizer"]["param_groups"][0]["lr"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    for parameter, gradient in zip(parameters, direct):
        parameter.grad = gradient
    parameters_before = [parameter.detach().clone() for parameter in parameters]
    before_state = copy.deepcopy(optimizer.state_dict())
    optimizer.step()
    model.forward()
    after = model.vp.detach().cpu().numpy().copy()
    parameter_deltas = [
        parameter.detach() - before_parameter
        for parameter, before_parameter in zip(parameters, parameters_before)
    ]
    dot_parameter = sum(
        float(torch.sum(gradient * delta))
        for gradient, delta in zip(direct, parameter_deltas)
        if gradient is not None
    )
    pressure_after = coarse.predict(after, local, config, data["wavelet_3"], device)
    objective_after = float(
        loss_fn.forward(
            torch.as_tensor(pressure_after, device=device) * mask_tensor,
            torch.as_tensor(local["p_3"], device=device) * mask_tensor,
        )
    )
    folder = root / "stage1_dip"
    folder.mkdir(exist_ok=True)
    torch.save(
        dict(
            parameter_names=names,
            data_gradients=[None if value is None else value.detach().cpu() for value in direct],
            chained_gradients=[
                None if value is None else value.detach().cpu() for value in chained
            ],
            parameter_updates=[value.detach().cpu() for value in parameter_deltas],
            optimizer_before=before_state,
            optimizer_after=optimizer.state_dict(),
            model_after=model.state_dict(),
        ),
        folder / "network_gradients.pt",
    )
    small.save_npz(
        folder / "velocity_update.npz",
        vp_before=before,
        vp_after=after,
        delta_v_m_s=after - before,
        physical_data_gradient=physical.detach().cpu().numpy(),
    )
    summary = dict(
        gradient_chain=records,
        passed=all(row["relative_error"] < 1.0e-5 for row in records),
        data_loss=float(loss.detach()),
        tv_gradient="not applicable: original Stage1 has no TV",
        data_loss_after_probe=objective_after,
        parameter_gradient_dot_update=dot_parameter,
        physical_gradient_dot_velocity_update=float(
            np.sum(physical.detach().cpu().numpy().astype("float64") * (after - before))
        ),
        scope="Frozen 40m Stage1 WS-dUOT DIP only; fine Stage2 remains ScaledGrid",
        actual_delta_v_rms_m_s=small.rms(after - before),
        smoke=smoke,
        source_sha256=small.sha256(path),
        seed=small.SEED,
    )
    small.save_json(folder / "summary.json", summary)
    print(summary, flush=True)
    if not summary["passed"]:
        raise RuntimeError("DIP参数链验证失败")


def main():
    """解析独立诊断；默认不运行优化反演，所有探测更新仅保存到S3目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=("fine_start", "band8_end", "final"), default="final")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--checkpoint-segments", type=int, default=12)
    parser.add_argument("--batch-qc", action="store_true")
    parser.add_argument("--dip-probe", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_device(args.device)
    root = s3.ROOT / "tv_balance" / ("smoke" if args.smoke else "formal")
    root.mkdir(parents=True, exist_ok=True)
    if args.batch_qc:
        batch_qc(root, args.device, args.checkpoint_segments)
    elif args.dip_probe:
        dip_probe(root, args.device, args.checkpoint_segments, args.smoke)
    else:
        diagnose(root, args.snapshot, args.smoke, args.device, args.checkpoint_segments)


if __name__ == "__main__":
    main()
