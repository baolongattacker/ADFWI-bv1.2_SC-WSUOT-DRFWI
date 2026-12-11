"""在一张绑定的 GPU 上并发运行四个隔离的进程，复用已有冻结炮集。"""

import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter, sleep
import traceback

import numpy as np
import torch

import run_sandbox as experiment


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_binding():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != experiment.CONFIG["gpu"]["uuid"]:
        raise RuntimeError("并发运行必须绑定实验指定的 A100")


def inputs(manifest):
    """加载只读模型和固定炮集，返回 [z,x] 物性、[炮,时间,道] 压力及沉积层掩码。"""
    frozen = experiment.FROZEN
    device = experiment.DEVICE
    with np.load(frozen / manifest["data"]) as data:
        model = {name: data[name] for name in ("vp_true", "vp_init", "rho", "x_m", "z_m")}
        geom = {name: data[name] for name in ("source_x", "source_x_train", "source_x_holdout",
                                             "source_z", "receiver_x", "receiver_z")}
    with np.load(frozen / manifest["wavelet"]["file"]) as data:
        pulse = data["wavelet"]
    with np.load(frozen / manifest["reference_file"]) as data:
        obs_train = torch.as_tensor(data["train"], device=device)
        obs_holdout = torch.as_tensor(data["holdout"], device=device)
    with np.load(frozen / manifest["step0_cycle_skip"]["pressure_file"]) as data:
        initial_holdout = experiment.raw_relative_l2(torch.as_tensor(data["holdout"], device=device), obs_holdout)
    vp_true = torch.as_tensor(model["vp_true"], device=device)
    grid_z = torch.as_tensor(model["z_m"], device=device)[:, None].expand_as(vp_true)
    settings = experiment.CONFIG["model"]
    sediment = grid_z >= settings["water_rows"] * settings["dz_m"]
    low, high = settings["deep_bounds_m"]
    deep = (grid_z >= low) & (grid_z <= high)
    return model, geom, pulse, obs_train, obs_holdout, vp_true, sediment, deep, initial_holdout


def worker(arm, attempt, batch, segments):
    """先算本组真实首步梯度，通过共同显存门后才启用 Adam。"""
    check_binding()
    experiment.STATUS_PATH = experiment.LOGS / f"status_{arm}.json"
    device = experiment.DEVICE
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("工作进程未绑定指定的单张 A100")
    seed = experiment.CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment.EFFECTIVE.update(batch_size=batch, checkpoint_segments=segments)
    settings = experiment.ARMS[arm]
    manifest = read_json(experiment.FROZEN / "manifest.json")
    model, geom, pulse, obs_train, obs_holdout, vp_true, sediment, deep, initial_holdout = inputs(manifest)
    effective = experiment.EFFECTIVE
    own_startup = experiment.RESULTS / arm / f"startup_{attempt}.json"
    experiment.update_status("first_gradient", arm=arm, batch_size=batch, checkpoint_segments=segments)
    started = perf_counter()
    try:
        op = experiment.make_operator(model["vp_init"], model["rho"], geom, pulse, effective["pml_cells"],
                                      trainable=True)
        ws = experiment.make_ws(settings["rho"], training=True, ntrain=len(obs_train)) if "rho" in settings else None
        objective = experiment.objective(op, obs_train, ws, arm, batch, segments, sediment,
                                         backward=True, components=arm == experiment.HYBRID)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower():
            experiment.save_json(own_startup, dict(phase="oom", pid=os.getpid(), error=str(exc)))
        raise
    first_seconds = perf_counter() - started
    experiment.save_json(own_startup, dict(phase="ready", pid=os.getpid(), seconds=first_seconds,
                                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                          peak_reserved_bytes=torch.cuda.max_memory_reserved(), **objective))
    gate = experiment.LOGS / f"startup_gate_{attempt}.json"
    supervisor_pid = int(os.environ["SANDBOX_LAUNCH_PID"])
    experiment.update_status("first_gradient_ready", arm=arm, first_gradient_seconds=first_seconds)
    while not gate.exists():
        os.kill(supervisor_pid, 0)
        sleep(.25)
    if read_json(gate)["decision"] != "train":
        return
    start = perf_counter()
    _, summary = experiment.run_arm(arm, (op, ws, objective, first_seconds), obs_train, obs_holdout,
                                    vp_true, sediment, deep, initial_holdout,
                                    hybrid_steps=experiment.CONFIG["optimization"]["hybrid_gradient_diagnostic_steps"])
    summary["worker_performance"] = dict(pid=os.getpid(), first_gradient_seconds=first_seconds,
                                         elapsed_after_startup_gate_s=perf_counter() - start,
                                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
    experiment.save_json(experiment.RESULTS / arm / "summary.json", summary)
    experiment.update_status("completed", arm=arm, completed_steps=experiment.CONFIG["optimization"]["steps"],
                             **summary["worker_performance"])


def spawn_workers(attempt, batch, segments):
    """工作进程每组分别写日志。正常运行阶段由 supervisor 保持独立后台托管。"""
    processes = {}
    for arm in experiment.ARMS:
        with (experiment.LOGS / f"{arm}_attempt{attempt}.log").open("x", encoding="utf-8") as log:
            processes[arm] = subprocess.Popen([sys.executable, "-u", __file__, "worker", arm, str(attempt),
                                               str(batch), str(segments)],
                                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    return processes


def startup_status(processes, attempt):
    """读取四个首步梯度结果，决定共用显存配置。"""
    while True:
        reports = {}
        for arm, process in processes.items():
            path = experiment.RESULTS / arm / f"startup_{attempt}.json"
            if path.exists():
                reports[arm] = read_json(path)
        if any(item["phase"] == "oom" for item in reports.values()):
            return False, reports
        failed = {arm: process.returncode for arm, process in processes.items() if process.poll() is not None}
        if failed:
            raise RuntimeError(f"并发启动阶段工作进程退出: {failed}")
        if len(reports) == len(processes):
            return True, reports
        sleep(.75)


def abort_startup(processes):
    """仅结束本调度器新建且尚未更新模型的子进程。"""
    for process in processes.values():
        if process.poll() is None:
            process.terminate()
    for process in processes.values():
        process.wait()


def supervisor():
    """协调共同资源设置并汇总四组结果，后台等待四组实际计算完成。"""
    check_binding()
    if os.environ.get("SANDBOX_LAUNCH_PID") != str(os.getpid()):
        raise RuntimeError("须通过并发实验的 launch.sh 提交")
    started = perf_counter()
    config = experiment.CONFIG
    effective = experiment.EFFECTIVE
    manifest = read_json(experiment.FROZEN / "manifest.json")
    effective["parallel_runtime"] = dict(workers=4, gpu_uuid=config["gpu"]["uuid"],
                                         python=sys.version, torch=str(torch.__version__),
                                         entrypoint_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                         inversion_sha256=hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest())
    oom_attempts = []
    for attempt, (batch, segments) in enumerate(experiment.BATCH_OPTIONS, 1):
        experiment.save_json(experiment.RUN / "config.json", config)
        processes = spawn_workers(attempt, batch, segments)
        pids = {arm: process.pid for arm, process in processes.items()}
        experiment.update_status("parallel_first_gradient", attempt=attempt, workers=pids,
                                 batch_size=batch, checkpoint_segments=segments)
        try:
            ready, reports = startup_status(processes, attempt)
        except Exception:
            abort_startup(processes)
            raise
        if ready:
            effective.update(batch_size=batch, checkpoint_segments=segments, startup_oom=oom_attempts,
                             microbatches_per_step=int(np.ceil(len(manifest["acquisition"]["source_x_train"]) / batch)))
            experiment.save_json(experiment.RUN / "config.json", config)
            experiment.save_json(experiment.LOGS / f"startup_gate_{attempt}.json", dict(decision="train"))
            break
        oom_attempts.append(dict(attempt=attempt, batch_size=batch, checkpoint_segments=segments, reports=reports))
        abort_startup(processes)
    else:
        raise RuntimeError("共同启动显存配置全部不足")
    experiment.update_status("parallel_inverting", attempt=attempt, workers=pids,
                             batch_size=batch, checkpoint_segments=segments, startup=reports)
    codes = {arm: process.wait() for arm, process in processes.items()}
    if any(codes.values()):
        raise RuntimeError(f"工作进程返回码: {codes}")
    finals, summaries = {}, {}
    for arm in experiment.ARMS:
        destination = experiment.RESULTS / arm
        finals[arm] = np.load(destination / "vp_final.npy")
        summaries[arm] = read_json(destination / "summary.json")
    effective["lr_cal_m_s"] = {arm: summary["lr_cal_m_s"] for arm, summary in summaries.items()}
    experiment.save_json(experiment.RUN / "config.json", config)
    with np.load(experiment.FROZEN / manifest["data"]) as data:
        experiment.plot_results(data, finals, summaries)
    experiment.save_json(experiment.RUN / "comparison_summary.json",
                         dict(experiment=config["experiment"], effective=effective, frozen=manifest,
                              parallel_elapsed_seconds=perf_counter() - started, workers=pids, arms=summaries,
                              figures=["velocity_comparison.png", "residual_comparison.png", "curves_and_profiles.png"]))
    experiment.update_status("completed", workers=pids, summary="comparison_summary.json")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "worker":
            arm = sys.argv[2]
            experiment.STATUS_PATH = experiment.LOGS / f"status_{arm}.json"
            worker(arm, *map(int, sys.argv[3:]))
        else:
            supervisor()
    except Exception as exc:
        traceback.print_exc()
        experiment.update_status("failed", error=str(exc))
        sys.exit(1)
