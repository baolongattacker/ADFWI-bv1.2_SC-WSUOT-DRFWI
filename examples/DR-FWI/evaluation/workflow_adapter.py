"""读取 custom_acoustic 的 engine 产物，只使用已保存的数据，不触发正演。"""

import json
from pathlib import Path

import numpy as np

from fwi_eval import GradientSnapshot, HistoryPoint, InversionResult, ModelReference, WaveformData, model_metrics
from workflow.config import load_config, resolve, resolve_stages
from workflow.data_io import checked_vp, load_data, read_checkpoint, read_json, require, sha256
from workflow.evaluate import holdout_fields


def _reference(bundle, settings):
    """从归档公共初模构造 [z,x] 参考域，区域边界为米制闭区间。"""
    data = bundle["data"]
    x, z, _ = bundle["coords"]
    ref = ModelReference(data["truth"], data.get("reference_start", data["start"]), x, z, bundle["sediment"])
    regions = settings.get("regions", {})
    masks = {}
    if "deep_z_m" in regions:
        masks["deep"] = ref.closed_region(z_m=regions["deep_z_m"])
    if "core_x_m" in regions:
        masks["core"] = ref.closed_region(x_m=regions["core_x_m"], z_m=regions["core_z_m"])
        if "deep" in masks:
            left = masks["deep"] & (x < regions["core_x_m"][0])
            right = masks["deep"] & (x > regions["core_x_m"][1])
            masks.update(deep_left=left, deep_right=right, deep_corners=left | right)
    for name, limits in regions.get("boxes", {}).items():
        require(name not in masks, f"重复区域 {name}")
        masks[name] = ref.closed_region(**limits)
    return ModelReference(ref.vp_true, ref.vp_initial, x, z, ref.eval_mask, masks)


def _history(folder, saved, stages, settings, terminal_l2, track, reference, vp):
    """恢复已接受步的 RMSE (m/s) 和实测留出比值，切频边界分别保留。"""
    samples = {}
    deep_mask = reference.regions.get("deep")
    # 现有诊断历史仅含论文深部定义。自定义区域缺少中间速度时只计算真实终点。
    use_paper = deep_mask is not None and settings["regions"].get("deep_z_m") == [2000, 2750]
    path = folder / "report/diagnostic_history.jsonl"
    if path.is_file():
        for row in map(json.loads, track(path).read_text().splitlines()):
            samples[row["stage"], row["update"]] = row
    rows = saved["history"]
    require([r["update"] for r in rows] == list(range(1, saved["update"] + 1)), "接受步记录缺失或乱序")
    history = []
    offset = 0
    for stage in stages:
        name = stage["name"]
        if offset >= len(rows):
            break
        fixed = stage["band_hz"] == settings["evaluation"].get("broadband_hz")
        end = min(offset + stage["updates"], len(rows))
        for i in range(offset, end + 1):
            sample = samples.get((name, i), {})
            ratio = sample.get("holdout_relative_l2")
            deep = None
            if use_paper and sample:
                deep = sample["model_error"]["regions"]["deep"]["rmse_m_s"]
            if deep_mask is not None and i == len(rows):
                deep = model_metrics(vp, reference.vp_true, deep_mask)["rmse_m_s"]
            if i == len(rows) and terminal_l2 is not None:
                ratio = terminal_l2
            rmse = None
            if i > offset:
                row = rows[i - 1]
                require((row["stage"], row["stage_step"]) == (name, i - offset), "阶段与历史顺序不符")
                rmse = row["model_error"]["sediment"]["updated_rmse_m_s"]
            history.append(HistoryPoint(i, name, ratio if fixed else None, ratio, effective_rmse_m_s=rmse, deep_rmse_m_s=deep))
        offset = end
    return history


def _waveforms(folder, cfg, bundle, stage, vp, metrics, track):
    """核对预测文件与终模，按训练时的同一口径读取 [炮,时间,道] 留出压力。"""
    path = folder / "report/holdout_prediction.npz"
    if not path.is_file():
        require(not metrics.get("prediction_sha256"), "已登记预测文件缺失")
        return None
    require(sha256(track(path)) == metrics.get("prediction_sha256"), "留出预测指纹不匹配")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["vp"], vp)
        np.testing.assert_array_equal(data["band_hz"], stage["band_hz"])
        prediction, ids, times = data["prediction"], data["shot_ids"], data["time_s"]
    ref, _ = holdout_fields(cfg, bundle, "cpu", stage=stage)
    x, z, t = bundle["coords"]
    case = bundle["holdout"]
    band = stage["band_hz"]
    state = (f"archive:{bundle['band_key']}", json.dumps(cfg.get("preprocessing", {}), sort_keys=True))
    return WaveformData(ref, prediction, t, times, x[case["source_x"]], x[case["receiver_x"]],
                        bundle["holdout_ids"], ids, state, state, z[case["source_z"]], z[case["receiver_z"]],
                        shot_set="holdout", band_hz=band if isinstance(band, list) else None)


def load_workflow(input_dirs, settings, *, partial=False):
    """读取同一冻结观测下的运行目录，返回公共参考、各方法结果和文件指纹。"""
    sources, runs = {}, []
    reference = None

    def track(path):
        """记录实际读取的本地文件 SHA256，返回原路径。"""
        sources[str(path)] = sha256(path)
        return path

    for directory in input_dirs:
        folder = Path(directory).resolve()
        cfg = load_config(track(folder / "config.yaml"), training=True)
        require(cfg["dataset"] == "custom_acoustic", "该入口需要 custom_acoustic 归档")
        saved = read_checkpoint(track(folder / "artifacts/checkpoint.pt"))
        recipe = saved["recipe"]
        stages = resolve_stages(cfg)
        done = saved["update"]
        total = sum(s["updates"] for s in stages)
        require(0 < done <= total and (partial or done == total), "未完成的运行须显式指定 --partial")
        status = folder / "report/run_status.json"
        if status.is_file():
            state = read_json(track(status))["state"]
            require(partial or state == "completed", f"{folder.name} 运行状态为 {state}")
        if not partial:
            require((folder / "artifacts/final_model.npz").is_file()
                    and (folder / "report/evaluation.json").is_file(), "缺少终模或阶段评价，请检查运行是否已结束")
        stage = stages[saved["stage_index"]]
        require(saved["history"][-1]["stage"] == stage["name"], "检查点与历史末步阶段不符")
        require(stage["name"] == saved["stage_name"] and recipe["dataset"] == cfg["dataset"]
                and recipe["pml"] == cfg["pml"] and recipe["band_hz"] == cfg.get("band_hz")
                and recipe.get("preprocessing", {}) == cfg.get("preprocessing", {})
                and recipe["training"] == {k: v for k, v in cfg["training"].items() if k != "updates"}
                and ("stages" not in cfg or recipe.get("stages") == stages), "配置与检查点不一致")
        bundle = load_data(cfg, stage=stage)
        fingerprints = bundle["fingerprints"]
        digest = fingerprints["manifest.json"]
        require(recipe["fingerprints"]["manifest.json"] == digest
                and recipe["fingerprints"].get("initial_vp") == fingerprints.get("initial_vp")
                and recipe["training_shots"] == bundle["ids"].tolist()
                and recipe["holdout_shots"] == bundle["holdout_ids"].tolist(), "观测、初模或炮集指纹不符")
        for key, value in fingerprints.items():
            path = resolve(cfg["initial_vp"]) if key == "initial_vp" else resolve(cfg["observations"]) / key
            sources[str(path)] = value
        if reference is None:
            reference = _reference(bundle, settings)
            shared = (digest, cfg.get("preprocessing", {}))
        require(shared == (digest, cfg.get("preprocessing", {})), "比较须使用同一观测和预处理")
        vp = checked_vp(saved, bundle)
        start = checked_vp({"vp": saved["run_initial_vp"]}, bundle)
        model_path = folder / "artifacts/final_model.npz"
        if model_path.is_file():
            with np.load(track(model_path), allow_pickle=False) as model:
                for key, expected in (("vp", vp), ("x", reference.x_m), ("z", reference.z_m)):
                    np.testing.assert_array_equal(model[key], expected)
        metrics_path = folder / "report/holdout_metrics.json"
        metrics = read_json(track(metrics_path)) if metrics_path.is_file() else {}
        if metrics:
            require(metrics["shot_ids"] == recipe["holdout_shots"] and metrics["backend"] == recipe["backend"],
                    "留出指标的炮集或后端不一致")
        ratio = metrics.get("pressure_relative_l2", {}).get("final")
        wave = _waveforms(folder, cfg, bundle, stage, vp, metrics, track)
        history = _history(folder, saved, stages, settings, ratio, track, reference, vp)
        np.testing.assert_allclose(history[-1].effective_rmse_m_s,
                                   model_metrics(vp, reference.vp_true, reference.eval_mask)["rmse_m_s"],
                                   rtol=1e-6, atol=1e-8, err_msg="末步模型指标与检查点不符")
        snap = None
        path = folder / "artifacts/gradient_snapshot.npz"
        if path.is_file():
            with np.load(track(path), allow_pickle=False) as data:
                step = int(data["step"])
                require(1 <= step <= done and saved["history"][step - 1].get("gradient_snapshot_sha256")
                        == sources[str(path)], "梯度与检查点不匹配")
                snap = GradientSnapshot(step, data["gradient_vp"], data["vp_before"], data["vp_after"],
                                        str(data["gradient_unit"]))
        metadata = dict(source=str(folder), seed=recipe["seed"], completed_steps=done, planned_steps=total,
                        backend=recipe["backend"], parameterization=cfg["training"]["parameterization"],
                        stages=stages, expected_waveform_relative_l2=ratio)
        runs.append(InversionResult(folder.name, folder.name, vp, start, reference.x_m, reference.z_m,
                                    history, wave, metadata, gradient_snapshot=snap))
    require(bool(runs), "至少提供一个结果目录")
    return reference, runs, dict(files=sources, adapter_sha256=sha256(Path(__file__)), regions=settings.get("regions", {}))
