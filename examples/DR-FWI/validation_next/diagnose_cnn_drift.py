"""只读复算 CNN 第 1–10 步均值漂移与第 10 步各层权重贡献。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from p0_common import DATA, device_name, p, region_masks, repair, sha256, training


STOP1 = DATA / "p0-stop1-20261209-220224-s5fhftyo"


@torch.no_grad()
def layer_attribution(folder, start, sediment, final, device):
    """以初始/终态权重前后两种替换顺序做望远镜分解，返回均值差 m/s。"""
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    p.require(state["update"] == 10 and not state["recipe"]["center_sediment"], "归因需要无中心化的第 10 步权重")
    wrapped = p.FreezeWater(repair.make_network("deep_cnn", device).network, sediment, device)
    trained = state["network"]
    parameters = dict(wrapped.named_parameters())
    initial = {key: value.detach().clone() for key, value in parameters.items()}
    # 固定历史潜变量和历史 GPU 初始输出缓冲区，只替换参数。
    wrapped.load_state_dict({**trained, **initial})
    groups = {}
    for key in parameters:
        part = key.split(".")
        tag = ".".join(part[2:4]) if part[2] == "CNN_Blocks" else part[2]
        groups.setdefault(tag, []).append(key)

    initial_vp = torch.as_tensor(start, device=device)

    def velocity():
        return (initial_vp + wrapped()).clamp(*p.BOUNDS).cpu().numpy()

    base = velocity()
    initial_error = float(np.abs(base - start).max())
    p.require(initial_error <= 1.e-6, f"归因网络初始场偏离归档初模 {initial_error:.6g} m/s")
    forward_paths = {}
    for label, order in (("input_to_output", list(groups)), ("output_to_input", list(reversed(groups)))):
        for key, tensor in initial.items():
            parameters[key].copy_(tensor)
        last = float(velocity()[sediment].mean(dtype=np.float64))
        terms = {}
        for group in order:
            for key in groups[group]:
                parameters[key].copy_(trained[key])
            mean = float(velocity()[sediment].mean(dtype=np.float64))
            terms[group] = mean - last
            last = mean
        forward_paths[label] = terms
    rebuilt = velocity()
    error = float(np.abs(rebuilt - final).max())
    p.require(error <= 1.e-6 and torch.equal(state["models"][-1], torch.from_numpy(final)),
              f"归因终模偏离归档计算 {error:.6g} m/s")
    mean_change = float((rebuilt.astype(np.float64) - base)[sediment].mean())
    contributions = {key: float(np.mean([values[key] for values in forward_paths.values()])) for key in groups}
    p.require(abs(sum(contributions.values()) - mean_change) < 1.e-8, "层归因加和未闭合")
    return dict(method="average_of_two_parameter_replacement_orders", units="m/s",
                weight_reconstruction_max_abs_m_s=error, mean_drift_m_s=mean_change,
                by_layer_m_s=contributions, order_specific_m_s=forward_paths,
                learned_bias_parameters=[key for key in parameters if key.endswith(".bias")])


def analyze(out, device):
    """由逐步日志定位漂移，再以归档权重进行终态层间分解。"""
    data, _, _, _, (x, z, _), _, _, _, _ = p.load_inputs()
    start = data["start"]
    sediment = region_masks(x, z)["sediment"]
    arms = {}
    for arm in training.ARMS:
        folder = STOP1 / f"b_{arm}"
        diag = folder / "cnn_step_diagnostics.jsonl"
        records = [json.loads(line) for line in diag.read_text(encoding="utf-8").splitlines()]
        with np.load(folder / "history.npz") as saved:
            models = saved["vp"]
            p.require(np.array_equal(saved["update"], np.arange(1, 11)) and np.array_equal(saved["initial_vp"], start),
                      "CNN 十步模型与冻结初模不一致")
        per_step = []
        old_bias = float((start - data["truth"])[sediment].mean(dtype=np.float64))
        for index, row in enumerate(records):
            bias = row["model_after_update"]["sediment"]["updated_bias_m_s"]
            physical_bias = float((models[index] - data["truth"])[sediment].mean(dtype=np.float64))
            p.require(row["update"] == index + 1 and abs(bias - physical_bias) < 1.e-8,
                      "CNN 物理偏差与日志不一致")
            per_step.append(dict(update=row["update"], sediment_bias_m_s=bias,
                                 incremental_mean_drift_m_s=bias - old_bias, step_rms_m_s=row["rms_m_s"],
                                 lr=row["lr"], retry=row["retry"], modules=row["modules"],
                                 regional_model=row["model_after_update"]))
            old_bias = bias
        arms[arm] = dict(
            steps=per_step, terminal_layer_attribution=layer_attribution(folder, start, sediment, models[-1], device),
            fingerprints={file.name: sha256(file) for file in (diag, folder / "checkpoint.pt", folder / "history.npz")})
    p.save_json(out / "cnn_drift_attribution.json", dict(
        baseline=str(STOP1), layer_norms_are_unsigned=True,
        attribution_is_endpoint_and_order_dependent=True, arms=arms))
    return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    p.require(args.out.is_dir() and not (args.out / "cnn_drift_attribution.json").exists(), "须提供新结果目录")
    analyze(args.out, device_name())
