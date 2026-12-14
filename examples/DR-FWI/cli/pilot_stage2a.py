"""提交后独立执行阶段 2A 的两条 A10 队列，并原子汇总各自通过的试探和诊断。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow.config import HERE, REPO, load_config
from workflow.data_io import read_json, save_json, sha256


V4 = HERE / "a100_multiscale_v4_dw"
TEMPLATES = HERE / "configs/marmousi_12p5m_dw"
TARGETS = [.25, .5, 1., 1.5, 2., 3.]
LANES = (("ws_ext", "deep_cnn_ws_duot", "grid_hybrid", "deep_cnn_l2_peak_15hz"),
         ("hybrid_ext", "deep_cnn_hybrid", "grid_ws_duot", "grid_l2_peak", "deep_cnn_l2_peak"))


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def gpu_inventory():
    """返回当前物理 GPU 编号、UUID、显存 (MiB) 与利用率 (%)。"""
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(command, text=True).splitlines()
    return [dict(zip(("index", "uuid", "name", "memory_mib", "utilization_percent"),
                     (value.strip() for value in line.split(",")))) for line in lines]


def verify_sources(manifest):
    for path, expected in manifest["workflow_source_sha256"].items():
        if sha256(REPO / path) != expected:
            raise ValueError(f"摸底程序哈希与启动时不匹配 {path}")


def prepare(out, gpu_ids):
    import numpy as np

    devices = {gpu["index"]: gpu for gpu in gpu_inventory()}
    if len(set(gpu_ids)) != 2 or any(devices.get(i, {}).get("name") != "NVIDIA A10" for i in gpu_ids):
        raise ValueError("阶段 2A 需要两张指定的 NVIDIA A10")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out / "logs").mkdir()
    (out / "configs").mkdir()

    def config(method, loss):
        return load_config(TEMPLATES / f"{method}_stage1_{loss}.yaml", training=True)

    references = {}
    frozen_manifest = V4 / "frozen/manifest.json"
    digest = sha256(frozen_manifest)
    summary = read_json(V4 / "results/comparison_summary.json")
    for name, arm in (("ws_ext", "ws_to_multiscale_l2"), ("hybrid_ext", "hybrid_to_multiscale_l2")):
        directory = V4 / "results/formal_memory_fix" / arm
        run = read_json(directory / "summary.json")
        path = directory / run["terminal_file"]
        if run["state"] != "completed" or run["completed_steps"] != 120 or run["manifest_sha256"] != digest:
            raise ValueError(f"不能使用未完成或观测版本不一致的 V4-DW {arm}")
        np.testing.assert_array_equal(np.load(path, allow_pickle=False),
                                      np.load(directory / "stage_models/stage_2c.npy", allow_pickle=False))
        references[name] = dict(file=str(path.relative_to(REPO)), sha256=sha256(path),
                                v4_last_update_rms_m_s=summary["arms"][arm]["last_step"]["step_rms_m_s"])
        cfg = config("grid", "l2_peak")
        cfg.update(band_hz=[2.5, 15.0], initial_vp=references[name]["file"])
        cfg["training"].update(updates=60, lr=1., grad_sigma_zx=[.8, 1.2],
                               first_step_rms_targets_m_s=[1., .5, .25], allow_segment_fallback=False)
        save_json(out / "configs" / f"{name}.yaml", cfg)

    for method in ("grid", "deep_cnn"):
        for loss in ("l2_peak", "ws_duot", "hybrid"):
            cfg = config(method, loss)
            # 首步对照仅改变参数化，冻结炮集、损失和物理更新 RMS。
            cfg["training"].pop("grad_sigma_zx", None)
            cfg["training"]["allow_segment_fallback"] = False
            save_json(out / "configs" / f"{method}_{loss}.yaml", cfg)

    archive = V4 / "frozen/models_and_geometry.npz"
    if sha256(archive) != read_json(frozen_manifest)["artifacts"][archive.name]:
        raise ValueError("V4-DW 冻结模型 SHA256 不匹配")
    high_model = out / "configs/hybrid_v2_12p5m.npy"
    with np.load(archive, allow_pickle=False) as models, high_model.open("xb") as stream:
        np.save(stream, models["hybrid_to_multiscale_l2"], allow_pickle=False)
    cfg = config("deep_cnn", "l2_peak")
    cfg.update(band_hz=[2.5, 15.0], initial_vp=str(high_model))
    save_json(out / "configs/deep_cnn_l2_peak_15hz.yaml", cfg)
    sources = [Path(__file__), HERE / "cli/step1_line_search.py", *sorted((HERE / "workflow").glob("*.py")),
               REPO / "ADFWI/propagator/acoustic_deepwave.py", REPO / "ADFWI/dip/model/CNN.py",
               REPO / "ADFWI/fwi/misfit/ws_duot.py"]
    save_json(out / "manifest.json", dict(
        created=now(), git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        python=sys.version, packages={key: version(key) for key in ("torch", "deepwave", "numpy", "scipy")},
        seed=1234, devices=[devices[i] for i in gpu_ids], lanes=LANES, target_rms_m_s=TARGETS,
        references=references, observation_manifest_sha256=digest, hybrid_v2_model_sha256=sha256(high_model),
        configs={path.name: sha256(path) for path in sorted((out / "configs").glob("*.yaml"))},
        workflow_source_sha256={str(path.relative_to(REPO)): sha256(path) for path in sources},
    ))


def worker(out, job):
    import torch

    from cli.step1_line_search import line_search
    from workflow.engine import run

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A10":
        raise ValueError("工作进程须仅绑定一张 A10")
    manifest = read_json(out / "manifest.json")
    verify_sources(manifest)
    cfg_path = out / "configs" / f"{job}.yaml"
    if sha256(cfg_path) != manifest["configs"][cfg_path.name]:
        raise ValueError("已冻结的摸底配置发生变化")
    cfg = load_config(cfg_path, training=True)
    result = out / job
    result.mkdir()
    print(f"{now()} PID={os.getpid()} {job} GPU={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    if job.endswith("_ext"):
        reference = manifest["references"][job]
        if sha256(REPO / reference["file"]) != reference["sha256"]:
            raise ValueError("V4-DW 续跑终模发生变化")
        run(cfg, 1234, result, device="cuda:0", diagnostic_every=10)
        return

    if job.endswith("_15hz") and sha256(Path(cfg["initial_vp"])) != manifest["hybrid_v2_model_sha256"]:
        raise ValueError("15 Hz CNN 初模发生变化")
    data = line_search(cfg, TARGETS, "cuda:0")
    save_json(result / "line_search.json", data)
    if job not in ("deep_cnn_ws_duot", "deep_cnn_hybrid"):
        return

    safe = [point for point in data["candidates"] if point["within_target_tolerance"]
            and point["training_loss_ratio"] < 1. and point["holdout_relative_l2_ratio"] is not None
            and point["holdout_relative_l2_ratio"] <= 1. and not point["physical_guard"]["reasons"]]
    if not safe:
        save_json(result / "smoke_gate.json", dict(state="blocked", reason="无训练损失下降且留出 L2 不升的首步"))
        return
    choice = min(safe, key=lambda point: (point["holdout_relative_l2_ratio"], point["target_rms_m_s"]))
    target = choice["target_rms_m_s"]
    smaller = sorted((p["target_rms_m_s"] for p in safe if p["target_rms_m_s"] < target), reverse=True)
    save_json(result / "smoke_gate.json", dict(state="passed", selected_target_rms_m_s=target,
                                               selection="minimum holdout L2 among safe first steps",
                                               first_step=choice))
    cfg["training"].update(updates=5, first_step_rms_targets_m_s=[target, *smaller])
    run(cfg, 1234, result / "smoke_5_steps", device="cuda:0", diagnostic_every=1)


def _diagnostics(folder, *, offset=0):
    path = folder / "report/diagnostic_history.jsonl"
    rows = []
    if not path.exists():
        return rows
    for row in map(json.loads, path.read_text().splitlines()):
        error = row["model_error"]
        rows.append(dict(update=row["update"], stage_update=offset + row["stage_step"],
                         rmse_m_s={k: error["regions"][k]["rmse_m_s"] for k in ("sediment", "core", "deep")},
                         wavelength_rmse_m_s={k: error["wavelength_rmse_m_s"][k] for k in ("100–200", "50–100", "<50")},
                         holdout_relative_l2=row["holdout_relative_l2"], direction_cosine=row.get("direction_cosine"),
                         objective_before_update=row.get("objective_before_update"),
                         objective_after_update=row.get("objective_after_update"),
                         retries=row.get("retries"), water_max_delta_m_s=row.get("water_max_delta_m_s"),
                         rms_update_m_s=row.get("rms_update_m_s"), memory=row.get("memory")))
    return rows


def summarize(out, states):
    summary = dict(jobs=states, extensions={}, line_searches={}, cnn_smoke={})
    for job in (name for lane in LANES for name in lane):
        folder = out / job
        if job.endswith("_ext"):
            rows = _diagnostics(folder, offset=60)
            minima = {}
            for key in ("sediment", "core", "deep"):
                if rows:
                    minima[key] = min(rows, key=lambda row: row["rmse_m_s"][key])["stage_update"]
            short = [row["wavelength_rmse_m_s"]["<50"] for row in rows]
            best_short = min(range(len(short)), key=short.__getitem__) if short else None
            summary["extensions"][job] = dict(samples=rows, lowest_rmse_15hz_step=minima,
                lowest_under_50m_error_15hz_step=rows[best_short]["stage_update"] if short else None,
                final_under_50m_rmse_increase_from_min_m_s=short[-1] - short[best_short] if short else None)
        elif (folder / "line_search.json").exists():
            data = read_json(folder / "line_search.json")
            summary["line_searches"][job] = dict(
                band_hz=data["band_hz"], baseline=data["baseline"],
                candidates=[{k: p[k] for k in ("target_rms_m_s", "rms_m_s", "training_loss_ratio",
                                               "holdout_relative_l2_ratio", "within_target_tolerance")}
                            for p in data["candidates"]])
            gate = folder / "smoke_gate.json"
            if gate.exists():
                diagnostics = _diagnostics(folder / "smoke_5_steps")
                summary["cnn_smoke"][job] = dict(gate=read_json(gate), samples=diagnostics,
                    holdout_rebound_steps=[b["stage_update"] for a, b in zip(diagnostics, diagnostics[1:])
                                           if b["holdout_relative_l2"] > a["holdout_relative_l2"]])

    save_json(out / "pilot_summary.json", summary)
    plot_line_searches(out, summary["line_searches"])
    return {name: dict(gate=smoke["gate"]["state"], accepted_steps=max(
        (row["stage_update"] for row in smoke["samples"]), default=0))
            for name, smoke in summary["cnn_smoke"].items()}


def plot_line_searches(out, searches):
    """统一 RMS 横轴和失配比值尺度绘制 Grid/CNN 对照。"""
    if not searches:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outcomes = ("training_loss_ratio", "holdout_relative_l2_ratio")
    labels = ("Training objective / initial", "Holdout L2 / initial")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, sharey="row", layout="constrained")
    cases = (("l2_peak", "2.5–8.5 Hz · L2"), ("ws_duot", "2.5–8.5 Hz · WS-dUOT"),
             ("hybrid", "2.5–8.5 Hz · Hybrid"), ("l2_peak_15hz", "2.5–15 Hz · L2"))
    for (loss, title), column in zip(cases, axes.T):
        column[0].set_title(title)
        for metric, label, axis in zip(outcomes, labels, column):
            axis.axhline(1., color=".65", linewidth=1)
            for method, name in (("grid", "Grid"), ("deep_cnn", "Deep CNN")):
                key = f"{method}_{loss}"
                if key in searches:
                    points = searches[key]["candidates"]
                    axis.plot([p["rms_m_s"] for p in points], [p[metric] for p in points], "o-", label=name)
            axis.set(ylabel=label, xlim=(0., 3.15))
            axis.grid(alpha=.2)
            if axis.get_legend_handles_labels()[0]:
                axis.legend()
        column[1].set_xlabel("Measured sediment ΔVp RMS (m/s)")
    fig.savefig(out / "step1_line_search.png", dpi=170)
    plt.close(fig)


def supervise(out):
    manifest = read_json(out / "manifest.json")
    verify_sources(manifest)
    active = {gpu["uuid"]: gpu for gpu in gpu_inventory()}
    for device in manifest["devices"]:
        snapshot = active[device["uuid"]]
        if int(snapshot["memory_mib"]) or int(snapshot["utilization_percent"]):
            raise RuntimeError(f"指定 A10 已有活动 {snapshot}")
    statuses = []
    save_json(out / "supervisor.json", dict(state="running", pid=os.getpid(), started_at=now(),
                                             devices=manifest["devices"], lanes=manifest["lanes"]))

    def lane(device, jobs):
        for job in jobs:
            logfile = out / "logs" / f"{job}.log"
            state_file = out / "logs" / f"{job}.json"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device["uuid"], PYTHONDONTWRITEBYTECODE="1")
            with logfile.open("xb") as log:
                process = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__)), "--out", str(out),
                                            "--job", job], env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                state = dict(job=job, state="running", gpu=device["index"], pid=process.pid, started_at=now(),
                             log=str(logfile))
                save_json(state_file, state)
                code = process.wait()
                state.update(state="completed" if code == 0 else "failed", exit_code=code, ended_at=now())
                save_json(state_file, state)
                statuses.append(state)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(lane, device, jobs) for device, jobs in zip(manifest["devices"], manifest["lanes"])]
        for result in results:
            result.result()
    statuses.sort(key=lambda status: status["job"])
    smoke_status = summarize(out, statuses)
    save_json(out / "supervisor.json", dict(
        state="completed_with_failures" if any(s["exit_code"] for s in statuses) else "completed",
        pid=os.getpid(), ended_at=now(), jobs=statuses, cnn_smoke=smoke_status,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", nargs=2, metavar=("GPU_WS", "GPU_HYBRID"))
    action.add_argument("--supervise", action="store_true")
    action.add_argument("--job", choices=[name for lane in LANES for name in lane])
    args = parser.parse_args()
    out = args.out.resolve()
    if args.prepare:
        prepare(out, args.prepare)
    elif args.supervise:
        supervise(out)
    else:
        worker(out, args.job)


if __name__ == "__main__":
    main()
