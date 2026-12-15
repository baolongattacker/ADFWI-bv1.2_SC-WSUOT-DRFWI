"""统一比较 workflow 实验目录与冻结 V4-DW 结果，图件绘制按需导入。"""

from pathlib import Path

import numpy as np

from ._event_matching import event_catalog, explicit_event_metrics, match_catalog
from .config import load_config, resolve_stages
from .data_io import checked_vp, load_data, read_checkpoint, read_json, require, save_json, sha256
from .evaluate import holdout_fields, paper_model_metrics, rel_l2_fp64


V4_DW = Path(__file__).resolve().parents[1] / "a100_multiscale_v4_dw"
SCALES = dict(vp_limits_m_s=[1400., 4800.], error_limits_m_s=[-800., 800.],
              update_limits_m_s=[-800., 800.], deep_x_km=[1.5, 6.], deep_z_km=[1.8, 2.75],
              profiles_x_km=[1.5, 3.75, 6.])


def _v4_runs(directories, frozen, partial):
    manifest_file = frozen / "manifest.json"
    fingerprint = sha256(manifest_file)
    manifest = read_json(manifest_file)
    qc = read_json(frozen / "qc_report.json")
    require(qc["passed"] is True and qc["manifest_sha256"] == fingerprint, "V4-DW 观测清单未通过冻结 QC")
    model_file = frozen / "models_and_geometry.npz"
    require(sha256(model_file) == manifest["artifacts"][model_file.name], "V4-DW 冻结模型指纹不一致")
    with np.load(model_file, allow_pickle=False) as source:
        truth, x, z, water, initial = (source[key] for key in ("vp_true", "x_m", "z_m", "water", "init_linear_fine"))
        starts = {arm: source[arm] for arm in manifest["config"]["arm_sources"]}

    def read_vp(path):
        vp = np.load(path, allow_pickle=False)
        bounds = manifest["config"]["vp_bounds_m_s"]
        require(vp.shape == truth.shape and np.isfinite(vp).all() and
                np.array_equal(vp[water], truth[water]) and vp.min() >= bounds[0] and vp.max() <= bounds[1],
                f"无效 V4-DW 模型 {path}")
        return vp

    runs = {}
    for folder in directories:
        run = read_json(folder / "summary.json")
        arm = run["arm"]
        require(arm in starts and arm not in runs and run["manifest_sha256"] == fingerprint,
                f"V4-DW 实验臂重复、未知或冻结版本不同 {folder}")
        require(partial or run["state"] == "completed", f"{arm} 尚未完成，请显式使用 --partial")
        states = {}
        for stage in manifest["config"]["stages"]:
            path = folder / "stage_models" / (stage["name"] + ".npy")
            label = f'{stage["band_hz"][1]:g} Hz'
            if path.is_file():
                states[label] = read_vp(path)
            elif not partial:
                raise ValueError(f"缺少阶段模型 {path}")

        terminal = read_vp(folder / run["terminal_file"])
        boundaries = []
        previous = starts[arm]
        for entry in run["boundaries"]:
            row = dict(entry)
            stage = next(spec for spec in manifest["config"]["stages"] if spec["name"] == row["stage"])
            row["band_hz"] = stage["band_hz"]
            if row["edge"] == "start":
                field = previous
            else:
                field = states.get(f'{stage["band_hz"][1]:g} Hz', terminal)
                previous = field
            row["model_metrics"] = paper_model_metrics(field, truth, x, z, ~water)
            if "event_matching" in row:
                row["event_matching"] = explicit_event_metrics(row["event_matching"])
            boundaries.append(row)
        history = run["history"]
        runs[arm] = dict(state=run["state"], start=starts[arm], terminal=terminal,
                         models=states, planned_labels=[f'{s["band_hz"][1]:g} Hz' for s in manifest["config"]["stages"]],
                         boundaries=boundaries, history=history, completed_steps=run["completed_steps"],
                         runtime=run["runtime"], elapsed_s=run["elapsed_s"], source=str(folder))
    return (truth, x, z, ~water, initial), runs, fingerprint, manifest["config"]["stages"][-1]["band_hz"]


def _workflow_models(folder, saved, stages, bundle):
    """从独占目录和续跑来源读取各阶段已发布模型，不修改归档。"""
    models = {}
    folders = [folder]
    recipe_path = folder / "artifacts/recipe.json"
    seen = {folder}
    while recipe_path.is_file():
        recipe = read_json(recipe_path)
        if "source_checkpoint" not in recipe:
            break
        original = Path(recipe["source_checkpoint"]).parent.parent.resolve()
        if original in seen:
            break
        seen.add(original)
        folders.append(original)
        recipe_path = original / "artifacts/recipe.json"
    total = 0
    for stage in stages:
        total += stage["updates"]
        if total > saved["update"]:
            break
        if len(stages) == 1 or total == saved["update"]:
            models[stage["name"]] = checked_vp(saved, bundle)
            continue
        for source in folders:
            path = source / "artifacts/stage_models" / (stage["name"] + ".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as fields:
                    np.testing.assert_array_equal(fields["x"], bundle["coords"][0])
                    np.testing.assert_array_equal(fields["z"], bundle["coords"][1])
                    models[stage["name"]] = fields["vp"]
                break
    return models


def _workflow_runs(directories, partial, device, broadband_hz):
    runs, reference, fingerprint = {}, None, None
    broad = None
    for folder in directories:
        name = folder.name
        require(name not in runs, f"实验目录名重复 {name}")
        cfg = load_config(folder / "config.yaml", training=True)
        stages = resolve_stages(cfg)
        saved = read_checkpoint(folder / "artifacts/checkpoint.pt")
        done = saved["update"]
        planned = sum(stage["updates"] for stage in stages)
        complete = done == planned
        require(partial or complete, f"{name} 仅完成 {done}/{planned}，请显式使用 --partial")
        first = load_data(cfg, stage=stages[0])
        truth, initial = first["data"]["truth"], first["data"]["start"]
        x, z, _ = first["coords"]
        sediment = first["sediment"]
        digest = first["fingerprints"]["manifest.json"]
        require(digest == saved["recipe"]["fingerprints"]["manifest.json"], f"{name} 配置与检查点观测不同")
        if reference is None:
            reference, fingerprint = (truth, x, z, sediment, initial), digest
            available = [b["band_hz"] for b in first.get("manifest", {}).get("bands", {}).values() if isinstance(b.get("band_hz"), list)]
            broad = broadband_hz if broadband_hz is not None else (
                max(available, key=lambda band: band[1] - band[0]) if available else stages[-1]["band_hz"])
        else:
            require(digest == fingerprint, "比较要求同一冻结观测归档")
            for actual, fixed in zip((truth, x, z, sediment), reference):
                np.testing.assert_array_equal(actual, fixed)
        start = saved["run_initial_vp"].numpy() if "run_initial_vp" in saved else initial
        terminal = checked_vp(saved, first)
        states = _workflow_models(folder, saved, stages, first)
        broad_stage = next((s for s in stages if s["band_hz"] == broad), dict(band_hz=broad))
        broad_bundle = first if broad_stage == stages[0] else load_data(cfg, stage=broad_stage)
        ref, predict = holdout_fields(cfg, broad_bundle, device, stage=broad_stage)
        dt = float(broad_bundle["dt_s"])
        pulse = broad_bundle.get("pulse", broad_bundle["case"].get("pulse"))
        catalog = event_catalog(ref, dt, pulse, broad)
        boundaries, begin, previous = [], 0, start
        for stage in stages:
            if begin >= done:
                break
            end = min(begin + stage["updates"], done)
            vp = states.get(stage["name"], terminal if end == done else None)
            if vp is None:
                require(partial, f"{name} 缺少阶段模型 {stage['name']}")
                break
            current_bundle = first if begin == 0 else load_data(cfg, stage=stage)
            if stage["band_hz"] == broad:
                current_ref, current_prediction = ref, predict
            else:
                current_ref, current_prediction = holdout_fields(cfg, current_bundle, device, stage=stage)
            for edge, step, field in (("start", begin, previous), ("end", end, vp)):
                broad_pressure = predict(field)
                current_pressure = broad_pressure if current_prediction is predict else current_prediction(field)
                boundaries.append(dict(stage=stage["name"], band_hz=stage["band_hz"], step=step, edge=edge,
                                       holdout_relative_l2=rel_l2_fp64(current_pressure, current_ref),
                                       broadband_holdout_relative_l2=rel_l2_fp64(broad_pressure, ref),
                                       event_matching=match_catalog(*catalog, broad_pressure, dt)))
            begin, previous = end, vp
        diagnostics = folder / "report/diagnostic_history.jsonl"
        holdout_by_step = {}
        if diagnostics.is_file():
            import json
            holdout_by_step = {row["update"]: row["holdout_relative_l2"]
                               for row in map(json.loads, diagnostics.read_text().splitlines()) if row["stage_step"]}
        history = []
        for row in saved["history"]:
            attempts = row.get("guard_attempts", [])
            entry = dict(row, step=row["update"], step_rms_m_s=row["rms_update_m_s"],
                         retries=row.get("retries", max(0, len(attempts) - 1)))
            if row["update"] in holdout_by_step:
                entry["holdout_relative_l2"] = holdout_by_step[row["update"]]
            history.append(entry)
        runs[name] = dict(state="completed" if complete else "partial", start=start, terminal=terminal,
                          models=states, planned_labels=[s["name"] for s in stages], boundaries=boundaries,
                          history=history, completed_steps=done, source=str(folder))
    return reference, runs, fingerprint, broad


def compare_runs(input_dirs, output_dir, *, partial=False, device="cpu", broadband_hz=None, v4_frozen=None):
    """比较同一观测归档的实验目录，原子写科研指标和 11 张统一物理坐标图。"""
    dirs = [Path(path).resolve() for path in input_dirs]
    out = Path(output_dir).resolve()
    require(dirs, "至少提供一个实验输出目录")
    if len(dirs) == 1 and (dirs[0] / "formal_memory_fix").is_dir():
        dirs = sorted(path.parent for path in (dirs[0] / "formal_memory_fix").glob("*/summary.json"))
    if len(dirs) == 1 and not (dirs[0] / "summary.json").exists() and not (dirs[0] / "config.yaml").exists():
        children = sorted(path.parent for path in dirs[0].glob("*/summary.json"))
        if children:
            dirs = children
    require(all(out != path and path not in out.parents for path in dirs), "输出目录须与输入隔离")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"比较输出目录须为空或尚不存在 {out}")
    if all((path / "summary.json").exists() for path in dirs):
        reference, runs, digest, broad = _v4_runs(dirs, Path(v4_frozen or V4_DW / "frozen"), partial)
    else:
        reference, runs, digest, broad = _workflow_runs(dirs, partial, device, broadband_hz)
    truth, x, z, sediment, initial = reference

    def metrics(vp):
        return paper_model_metrics(vp, truth, x, z, sediment)

    def differences(final, start):
        return dict(region_rmse_delta_m_s={key: row["rmse_m_s"] - start["regions"][key]["rmse_m_s"]
                                          for key, row in final["regions"].items()},
                    wavelength_rmse_delta_m_s={k: v - start["wavelength_rmse_m_s"][k]
                                               for k, v in final["wavelength_rmse_m_s"].items()})

    start_metrics = dict(init_linear_fine=metrics(initial))
    arms = {}
    for name, run in runs.items():
        start_metrics[name] = metrics(run["start"])
        terminal = metrics(run["terminal"])
        boundaries = run["boundaries"]
        arms[name] = dict(state=run["state"], source=run["source"], completed_steps=run["completed_steps"],
                          terminal_model=terminal, terminal_minus_start=differences(terminal, start_metrics[name]),
                          completed_model_metrics={key: metrics(field) for key, field in run["models"].items()},
                          missing_stages=[key for key in run["planned_labels"] if key not in run["models"]],
                          boundaries=boundaries, last_step=run["history"][-1] if run["history"] else None,
                          **{key: run[key] for key in ("runtime", "elapsed_s") if key in run})
    if "l2_to_multiscale_l2" in arms:
        baseline = arms["l2_to_multiscale_l2"]
        for row in arms.values():
            if row["state"] == baseline["state"] == "completed":
                row["terminal_minus_l2_arm"] = differences(row["terminal_model"], baseline["terminal_model"])
    summary = dict(partial=partial, manifest_sha256=digest, start_metrics=start_metrics, arms=arms,
                   broadband_hz=broad, spectral_basis="orthonormal 2-D DCT-II (cycles/m), DC in >800 m", scales=SCALES)
    out.mkdir(parents=True, exist_ok=True)
    from ._comparison_plots import make_figures

    make_figures(out, summary, runs, truth, x / 1000, z / 1000)
    save_json(out / "comparison_summary.json", summary)
    return summary
