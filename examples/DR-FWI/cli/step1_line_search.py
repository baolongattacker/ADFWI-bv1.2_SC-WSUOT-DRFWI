"""在一个初始 Vp 上计算一次完整训练梯度，用真实 FP32 Adam 首步评估候选 RMS。"""

import argparse
from copy import deepcopy
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow.config import load_config, positive, resolve_stages
from workflow.data_io import checked_vp, load_data, save_json
from workflow.engine import (
    _gradients, _is_cuda_device, _make_guard, _make_optimizer_and_scheduler, _velocity, adam_rms_candidate,
)
from workflow.evaluate import holdout_fields, paper_model_metrics, rel_l2_fp64
from workflow.model_loss import backward_hybrid_start, build_stage, calibrate_hybrid, hybrid_gradient_metrics, objective


def line_search(cfg, targets, device, *, stage_name=None):
    """固定初始模型和全训练炮梯度，返回每个目标 (m/s) 的首步训练与独立留出指标。"""
    if not targets or not all(positive(target) for target in targets):
        raise ValueError("target-rms 须为有限正数列表 (m/s)")
    stages = resolve_stages(cfg)
    stage = stages[0] if stage_name is None else next((s for s in stages if s["name"] == stage_name), None)
    if stage is None:
        raise ValueError(f"未知阶段 {stage_name!r}")
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    bundle = load_data(cfg, stage=stage)
    tr = cfg["training"]
    init = bundle["data"]["start"]
    prop, network, loss = build_stage(cfg, bundle, init, device, stage=stage)
    optimizer, _ = _make_optimizer_and_scheduler(network, stage, tr)
    if any(p.dtype != torch.float32 for p in network.parameters()):
        raise TypeError("首步线搜索要求 FP32 参数")

    def velocity():
        return _velocity(prop)

    previous = velocity()
    np.testing.assert_array_equal(previous.cpu().numpy(), init)
    obs = torch.as_tensor(bundle["obs"], device=device)
    sediment = torch.as_tensor(bundle["sediment"], device=device)
    guard = _make_guard(cfg, bundle, device)
    is_cuda = _is_cuda_device(device)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def peak():
        return dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                    reserved_bytes=torch.cuda.max_memory_reserved(device)) if is_cuda else None

    def cost(backward=False):
        return objective(prop, loss, obs, tr, backward=backward, grad_sigma_zx=stage.get("grad_sigma_zx"),
                         water_rows=bundle["water_rows"], network=network)

    hybrid = None
    if stage.get("hybrid_calibration"):
        base, terms, physical = calibrate_hybrid(
            cfg, bundle, stage, previous, loss, obs, sediment, device, tr["checkpoint_segments"])
        training_before = backward_hybrid_start(prop, loss, stage, network, bundle["water_rows"],
                                                base, terms, physical)
        hybrid = dict(lambda_base=base, weight_effective=loss.hybrid_weight,
                      step0=hybrid_gradient_metrics(physical, sediment, base))
        del physical
    else:
        training_before = cost(backward=True)
    _gradients(network)
    gradient_peak = peak()
    if training_before <= 0:
        raise ValueError("训练初始损失须为正以计算候选比值")

    ref, predict = holdout_fields(cfg, bundle, device, stage=stage)
    holdout_before = rel_l2_fp64(predict(init), ref)
    truth = bundle["data"]["truth"]
    x, z, _ = bundle["coords"]

    def model_error(vp):
        regions = paper_model_metrics(vp, truth, x, z, bundle["sediment"], spectrum=False)["regions"]
        return {key: regions[key]["rmse_m_s"] if key in regions else None for key in ("sediment", "core")}

    rmse_before = model_error(init)
    weights = deepcopy(network.state_dict())
    adam = deepcopy(optimizer.state_dict())

    def restore():
        # Adam.step 不就地修改 .grad。每个长度都从同一 FP32 参数及空 Adam 状态出发。
        network.load_state_dict(weights)
        optimizer.load_state_dict(deepcopy(adam))

    candidates = []
    try:
        for target in targets:
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            candidate, best, trials = adam_rms_candidate(
                optimizer, restore, velocity, previous, sediment, target, stage["lr"])
            water = (candidate - previous)[~sediment]
            water_max = float(water.abs().max()) if water.numel() else 0.
            if water_max != 0.:
                raise ValueError(f"冻结水层变化 {water_max:g} m/s")
            vp = checked_vp(dict(vp=candidate.cpu()), bundle)
            training_after = cost()
            holdout_after = rel_l2_fp64(predict(vp), ref)
            rmse_after = model_error(vp)
            candidates.append(dict(
                target_rms_m_s=target, **best, calibration=trials,
                within_target_tolerance=abs(best["rms_m_s"] / target - 1.) <= .05,
                training_loss=training_after, training_loss_ratio=training_after / training_before,
                holdout_relative_l2=holdout_after,
                holdout_relative_l2_ratio=holdout_after / holdout_before if holdout_before else None,
                rmse_m_s=rmse_after, rmse_change_m_s={key: rmse_after[key] - value if value is not None else None
                                                      for key, value in rmse_before.items()},
                water_max_delta_m_s=water_max, peak_gpu_memory=peak(),
                physical_guard=guard.inspect(previous, candidate) if guard is not None else None,
            ))
    finally:
        restore()
        if optimizer.state or not torch.equal(velocity(), previous):
            raise RuntimeError("首步试探后模型或优化器回滚失败")

    return dict(stage=stage["name"], band_hz=stage["band_hz"], backend=cfg.get("backend", "adfwi"),
                loss_type=stage["loss_type"], parameterization=tr["parameterization"], seed=1234,
                train_shots=bundle["ids"].tolist(), holdout_shots=bundle["holdout_ids"].tolist(),
                input_fingerprints=bundle["fingerprints"], hybrid=hybrid, gradient_peak_gpu_memory=gradient_peak,
                baseline=dict(training_loss=training_before, holdout_relative_l2=holdout_before,
                              rmse_m_s=rmse_before), candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--target-rms", type=float, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", help="单独测试指定阶段频带，仍从配置的初模出发")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("JSON 输出已存在，请使用新路径")
    cfg = load_config(args.config, training=True)
    result = line_search(cfg, args.target_rms, args.device, stage_name=args.stage)
    save_json(args.out, result)


if __name__ == "__main__":
    main()
