"""读取实验 YAML 和启动器冻结的参数。不依赖额外安装。"""

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"配置键重复：{key}")
        result[key] = value
    return result


def read_yaml(path):
    """读取 YAML 1.2 的 JSON 子集，保持配置在现有 ADFWI 环境中可用。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}：请使用仓库示例的 JSON 格式 YAML（{error}）") from error


def resolve(value):
    """仓库相对路径和绝对路径均可用于配置。"""
    return (REPO / value).resolve()


def fields(values, required, optional=()):
    if not isinstance(values, dict):
        raise ValueError("配置必须为映射")
    missing = sorted(set(required) - values.keys())
    extra = sorted(values.keys() - set(required) - set(optional))
    if missing or extra:
        raise ValueError(f"配置缺少 {missing}，未知字段 {extra}")


def positive(value, *, integer=False):
    return (type(value) is int if integer else type(value) in (float, int)) and math.isfinite(value) and value > 0


def load_config(path, *, training):
    """校验频带（Hz）、PML 格数、目标和更新配方；返回原始配置。"""
    cfg = read_yaml(path)
    fields(cfg, ("dataset", "observations", "band_hz", "pml"),
           ("event_reference", "training", "train_shots", "holdout_band_hz"))
    if cfg["dataset"] not in ("marmousi_221x601", "marmousi_25m"):
        raise ValueError("未知数据集")
    if not isinstance(cfg["observations"], str) or not cfg["observations"]:
        raise ValueError("observations 必须为观测归档路径")
    small = cfg["dataset"] == "marmousi_221x601"
    allowed = {6: 64, 10: 64} if small else {3: 96, 5: 112}
    band = cfg["band_hz"]
    fields(cfg["pml"], ("type", "cells"))
    if (type(band) is not int or band not in allowed or cfg["pml"] !=
            {"type": "split_pml", "cells": allowed[band]} or type(cfg["pml"]["cells"]) is not int):
        raise ValueError("频带与冻结 Split-PML 配方不一致")
    if "event_reference" in cfg and (not small or not isinstance(cfg["event_reference"], str)
                                     or not cfg["event_reference"]):
        raise ValueError("event_reference 必须是 221×601 的冻结事件目录")
    if "holdout_band_hz" in cfg:
        if small or type(cfg["holdout_band_hz"]) is not int or cfg["holdout_band_hz"] not in (3, 5, 8, 11):
            raise ValueError("25 m 留出评测频带应为 3、5、8 或 11 Hz")
    if not small:
        count = cfg.get("train_shots")
        if count != 9 or type(count) is not int:
            raise ValueError("25 m 工作流当前接入 9 炮预演配方")
    elif "train_shots" in cfg:
        raise ValueError("221×601 炮集由冻结掩码定义")
    if "training" not in cfg and not training:
        return cfg
    tr = cfg.get("training")
    fields(tr, ("loss_type", "parameterization", "center_sediment", "updates", "batch_size",
                "checkpoint_segments", "lr", "adam_eps", "decay_every", "decay"),
           ("first_step_rms_targets_m_s", "subsequent_guard", "depth_taper"))
    losses = ("l2_squared", "ws_duot") if small else ("l2_trace_norm", "ws_duot")
    methods = ("grid", "smooth_grid", "deep_cnn") if small else ("deep_cnn",)
    if tr["loss_type"] not in losses or tr["parameterization"] not in methods:
        raise ValueError("参数化或目标与已接入的数据集不兼容")
    if type(tr["center_sediment"]) is not bool or (not small and tr["center_sediment"]):
        raise ValueError("center_sediment 须显式布尔配置，25 m 历史配方为 false")
    for key in ("updates", "batch_size", "checkpoint_segments", "decay_every"):
        if not positive(tr[key], integer=True):
            raise ValueError(f"{key} 须为正整数")
    for key in ("lr", "adam_eps", "decay"):
        if not positive(tr[key]):
            raise ValueError(f"{key} 须为有限且正的数值")
    if tr["decay"] > 1:
        raise ValueError("decay 须不大于 1")
    targets = tr.get("first_step_rms_targets_m_s", [])
    if not isinstance(targets, list) or not all(positive(v) for v in targets):
        raise ValueError("实际首步 ΔVp RMS 目标须为正数列表（m/s）")
    if any(b >= a for a, b in zip(targets, targets[1:])):
        raise ValueError("首步回溯目标必须严格递减")
    if "subsequent_guard" in tr and (type(tr["subsequent_guard"]) is not bool or
                                     (tr["subsequent_guard"] and not small)):
        raise ValueError("subsequent_guard 须为布尔值，目前仅 221×601 支持")
    if "depth_taper" in tr and small:
        raise ValueError("depth_taper 仅用于 25 m CNN 配方")
    return cfg


def launch_context():
    """返回冻结配置、独占输出路径和显式种子。"""
    names = ("ADFWI_EXPERIMENT_CONFIG", "ADFWI_EXPERIMENT_DIR", "ADFWI_EXPERIMENT_SEED")
    if any(name not in os.environ for name in names):
        raise ValueError("请通过 launch_experiment.py 启动")
    config, out, seed = (os.environ[name] for name in names)
    return Path(config), Path(out), int(seed)
