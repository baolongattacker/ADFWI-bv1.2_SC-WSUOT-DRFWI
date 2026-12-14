"""从已完成的 V4-DW 归档读取模型及已处理的留出波形，全程不用正演框架。"""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from fwi_eval import HistoryPoint, InversionResult, ModelReference, WaveformData, model_metrics
from fwi_eval.report import sha256


def _history(summary, stages):
    """合并已接受更新与阶段边界。切换步分别保留前一频带终点、后一频带起点。"""
    records = {(r["stage"], r["step"]): dict(r) for r in summary["history"]}
    if [r["step"] for r in summary["history"]] != list(range(1, summary["completed_steps"] + 1)):
        raise ValueError("missing or unordered V4-DW accepted updates")
    for boundary in summary["boundaries"]:
        key = (boundary["stage"], boundary["step"])
        row = records.setdefault(key, {})
        row.update(boundary)
        row["regions"] = boundary["model_metrics"]["regions"]
    order = {s["name"]: i for i, s in enumerate(stages)}
    history = []
    for stage, step in sorted(records, key=lambda k: (k[1], order[k[0]])):
        r = records[stage, step]
        history.append(HistoryPoint(step, stage, r.get("broadband_holdout_relative_l2"),
                                    r.get("holdout_relative_l2"),
                                    effective_rmse_m_s=r["regions"]["sediment"]["rmse_m_s"],
                                    deep_rmse_m_s=r["regions"]["deep"]["rmse_m_s"]))
    return history


def _reference(models, regions):
    """按 V4-DW 论文分区（闭区间，m）构造参考对象。两侧严格排除中心边界。"""
    ref = ModelReference(models["vp_true"], models["init_linear_fine"],
                         models["x_m"], models["z_m"], ~models["water"])
    deep = ref.closed_region(z_m=regions["deep_z_m"])
    core = ref.closed_region(x_m=regions["core_x_m"], z_m=regions["core_z_m"])
    left = deep & (ref.x_m < regions["core_x_m"][0])
    right = deep & (ref.x_m > regions["core_x_m"][1])
    return replace(ref, regions=dict(deep=deep, core=core, deep_left=left,
                                     deep_right=right, deep_corners=left | right))


def load_v4_dw(input_dir, frozen_dir, settings):
    """返回公共参考、方法列表和来源指纹，仅读取冻结清单所对应的完整实验。"""
    root, frozen = Path(input_dir).resolve(), Path(frozen_dir).resolve()
    files = {}

    def track(path):
        """登记实际读取的文件，用于只读回归和报告溯源。"""
        files[str(path)] = sha256(path)
        return path

    manifest_path = track(frozen / "manifest.json")
    digest = files[str(manifest_path)]
    manifest = json.loads(manifest_path.read_text())
    qc = json.loads(track(frozen / "qc_report.json").read_text())
    if qc["passed"] is not True or qc["manifest_sha256"] != digest:
        raise ValueError("frozen manifest has not passed QC")
    config = manifest["config"]
    final_stage = config["stages"][-1]
    band = final_stage["band_hz"]
    if (band != settings["evaluation"]["broadband_hz"] or manifest["model_units"]["vp"] != "m/s"):
        raise ValueError("V4-DW band or velocity unit mismatch")

    def artifact(name):
        """核对清单中的冻结数组 SHA256。"""
        path = track(frozen / name)
        if files[str(path)] != manifest["artifacts"][name]:
            raise ValueError(f"frozen file hash mismatch: {name}")
        return path

    with np.load(artifact("models_and_geometry.npz"), allow_pickle=False) as src:
        models = dict(src)
    ref = _reference(models, settings["regions"])
    if list(ref.vp_true.shape) != config["shape_zx"]:
        raise ValueError("V4-DW grid mismatch")
    ntrain = manifest["geometry"]["ntrain"]
    ids = np.arange(ntrain, len(models["source_x"]))
    np.testing.assert_array_equal(models["source_x"], np.r_[models["source_x_train"], models["source_x_holdout"]])
    if ntrain != len(models["source_x_train"]) or len(ids) != manifest["geometry"]["nholdout"]:
        raise ValueError("V4-DW shot split mismatch")
    for key in ("source_x", "source_z", "receiver_x", "receiver_z"):
        axis = ref.x_m if key.endswith("x") else ref.z_m
        index = models[key]
        if index.dtype.kind not in "iu" or index.min() < 0 or index.max() >= len(axis):
            raise ValueError(f"invalid geometry indices: {key}")
    times = np.arange(config["nt"]) * config["dt_s"]
    # obs 和 prediction 均已做散射场处理、频带限制及相同的记录窗，切勿重复施加。
    state = ("V4-DW:scattered", "band:%g-%gHz" % tuple(band), "V4-DW:record_taper")
    observed = None
    labels = {"l2_to_multiscale_l2": "L2 → L2", "ws_to_multiscale_l2": "WS → L2",
              "hybrid_to_multiscale_l2": "Hybrid → L2"}
    parent = root / "formal_memory_fix" if (root / "formal_memory_fix").is_dir() else root
    folders = [parent] if (parent / "summary.json").is_file() else [
        parent / name for name in config["arm_sources"]]
    runs = []
    for folder in folders:
        summary = json.loads(track(folder / "summary.json").read_text())
        arm = summary["arm"]
        done = summary["completed_steps"]
        if (summary["manifest_sha256"] != digest or arm not in config["arm_sources"]
                or summary["state"] != "completed" or done != sum(s["steps"] for s in config["stages"])):
            raise ValueError(f"incomplete or inconsistent V4-DW run: {folder}")
        terminal = (folder / summary["terminal_file"]).resolve()
        if terminal.parent != folder:
            raise ValueError("unexpected terminal path")
        final = np.load(track(terminal), allow_pickle=False)
        start = models[arm]
        lo, hi = config["vp_bounds_m_s"]
        for vp in (start, final):
            if vp.shape != ref.vp_true.shape or vp.min() < lo or vp.max() > hi:
                raise ValueError("invalid V4-DW velocity")
            np.testing.assert_array_equal(vp[models["water"]], ref.vp_true[models["water"]])
        # 保持与归档的分区和真实更新历史完全一致，不把其他分区的历史接入当前图。
        for key, mask in dict(sediment=ref.eval_mask, **ref.regions).items():
            actual = model_metrics(final, ref.vp_true, mask)
            expected = summary["model_metrics"]["regions"][key]
            if actual["nodes"] != expected["nodes"]:
                raise ValueError(f"region differs from archive: {key}")
            for metric in ("rmse_m_s", "bias_m_s"):
                np.testing.assert_allclose(actual[metric], expected[metric], rtol=1e-6, atol=1e-8)
        wave = None
        path = folder / "diagnostic_inputs" / f"{final_stage['name']}_end_{done:04d}.npz"
        if path.is_file():
            if observed is None:
                with np.load(artifact("bands/" + final_stage["file"] + ".npz"), allow_pickle=False) as src:
                    observed = src["obs"][ids]
            with np.load(track(path), allow_pickle=False) as src:
                np.testing.assert_array_equal(src["vp"], final)
                predicted = src["prediction"]
            wave = WaveformData(observed, predicted, times, times,
                                ref.x_m[models["source_x"][ids]], ref.x_m[models["receiver_x"]],
                                ids, ids, state, state, ref.z_m[models["source_z"][ids]],
                                ref.z_m[models["receiver_z"]], shot_set="holdout", band_hz=band)
        metadata = {k: summary.get(k) for k in ("completed_steps", "initial_v2_step", "elapsed_s",
                                                "peak_allocated_bytes", "peak_reserved_bytes")}
        metadata.update(gpu=summary["runtime"]["gpu"], source=str(folder), bandwidth_hz=band)
        history = _history(summary, config["stages"])
        if history[-1].step != done or history[-1].broadband_holdout_rel_l2 is None:
            raise ValueError("no corresponding final broadband boundary")
        metadata["expected_waveform_relative_l2"] = history[-1].broadband_holdout_rel_l2
        runs.append(InversionResult(arm, labels.get(arm, arm), final, start, ref.x_m, ref.z_m,
                                    history=history, waveforms=wave,
                                    metadata=metadata))
    return ref, runs, dict(files=files, seed=config["seed"], repo_head=manifest["repo_head"],
                           regions=settings["regions"], effective="sediment", stages=config["stages"],
                           region_boundaries="closed core and deep; strict lateral exterior")
