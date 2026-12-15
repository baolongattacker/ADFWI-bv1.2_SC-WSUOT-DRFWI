"""在派发前检查单频参数化和目标函数消融，禁止隐式增加实验组。"""

from copy import deepcopy
import json
from pathlib import Path
import re

from .config import fields, load_config, read_yaml, resolve
from .data_io import load_data, read_json, require, save_json, sha256


def check_controls(configs):
    """核对单频消融的控制变量，返回共同参数与逐组差异，不运行正演。"""
    shared = None
    changes, rates, combinations = {}, {}, set()
    calibration = None
    for name, cfg in configs.items():
        common = deepcopy(cfg)
        tr = common["training"]
        require(cfg["dataset"] == "custom_acoustic" and "stages" not in cfg, "消融表仅接受单频自包含观测")
        require(tr.get("first_step_rms_targets_m_s") and tr.get("subsequent_guard"), "消融须启用首步标定和后续保护")
        require(not tr.get("grad_sigma_zx"), "纯参数化消融禁止额外的 Grid 梯度平滑")
        method, loss, lr = tr.pop("parameterization"), tr.pop("loss_type"), tr.pop("lr")
        require((method, loss) not in combinations, "参数化与目标函数组合重复")
        combinations.add((method, loss))
        require(rates.setdefault(method, lr) == lr, "同一参数化的初始学习率不同")
        row = dict(parameterization=method, loss_type=loss, lr=lr)
        if loss == "hybrid":
            options = {k: tr.pop(k) for k in ("hybrid_calibration", "hybrid_weight") if k in tr}
            if calibration is None:
                calibration = options
            require(options == calibration, "Hybrid 权重策略不一致")
            row.update(options)
        if shared is None:
            shared = common
        require(common == shared, f"{name} 存在未授权的控制变量差异")
        changes[name] = row
    require(len(changes) >= 2, "消融至少需要两组")
    return dict(common=shared, differences=changes)


def build_matrix(spec_path, output, gpu_uuids=None):
    """展开声明的组合，保存完整 YAML、指纹与差异，可选输出批处理清单。"""
    spec = read_yaml(spec_path)
    fields(spec, ("base_config", "seed", "lr_by_method", "experiments"),
           ("hybrid_calibration", "diagnostics"))
    require(type(spec["seed"]) is int and spec["seed"] == 1234, "当前引擎锁定种子 1234")
    base = load_config(resolve(spec["base_config"]), training=True)
    configs = {}
    for name, row in spec["experiments"].items():
        require(re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", name), "组名须使用小写 snake_case")
        fields(row, ("parameterization", "loss_type"))
        cfg = deepcopy(base)
        tr = cfg["training"]
        tr.update(row, lr=spec["lr_by_method"][row["parameterization"]])
        if row["loss_type"] == "hybrid":
            tr["hybrid_calibration"] = spec["hybrid_calibration"]
        if "diagnostics" in spec:
            cfg["diagnostics"] = spec["diagnostics"]
        configs[name] = cfg
    report = check_controls(configs)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    jobs, hashes = [], {}
    for name, cfg in configs.items():
        path = root / (name + ".yaml")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(cfg, stream, indent=2, ensure_ascii=False, allow_nan=False)
        load_config(path, training=True)
        hashes[str(path)] = sha256(path)
        jobs.append(dict(config=str(path), out=str(root / "runs" / name), seed=spec["seed"]))
    # 同一份归档和初模只需核验一次，包含几何、子波、观测与掩码的字节指纹。
    bundle = load_data(base)
    require(len(bundle["holdout_ids"]) > 0, "消融需要留出炮")
    report.update(seed=spec["seed"], spec_sha256=sha256(spec_path), configs=hashes,
                  inputs=bundle["fingerprints"], training_shots=bundle["ids"].tolist(),
                  holdout_shots=bundle["holdout_ids"].tolist(), jobs=jobs)
    audit = root / "controls.json"
    save_json(audit, report)
    if gpu_uuids:
        save_json(root / "jobs.yaml", dict(gpu_uuids=gpu_uuids, jobs=jobs, controls=str(audit)))
    return report


def verify_matrix(path, jobs):
    """派发前核对冻结配置、种子、炮集来源与作业表，拒绝替换初模或插入接力。"""
    report = read_json(resolve(path))
    require(report["jobs"] == jobs, "消融作业表与冻结清单不同")
    configs = {}
    for row in jobs:
        file = resolve(row["config"])
        require(sha256(file) == report["configs"][str(file)], f"消融配置已修改 {file}")
        configs[file.stem] = load_config(file, training=True)
    checked = check_controls(configs)
    require(all(checked[k] == report[k] for k in checked), "消融差异与清单不一致")
    bundle = load_data(next(iter(configs.values())))
    require(bundle["fingerprints"] == report["inputs"], "冻结数据或初始速度已变化")
    return report["configs"]
