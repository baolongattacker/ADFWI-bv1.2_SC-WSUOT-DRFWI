"""在显式指定的空闲 GPU 上派发独立任务，记录退出码。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow.config import HERE, REPO, fields, load_config, read_yaml, resolve


def idle_gpus():
    """查询当前显存与计算进程，仅用于分配此主机上的独立任务。"""
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    occupied = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    return {uuid for uuid, used in (line.strip().split(", ") for line in memory.splitlines())
            if int(used) == 0 and uuid not in occupied}


def gpu_lock(uuid):
    """避免同一用户在本机启动的两份同类批处理争抢 GPU。"""
    path = Path(tempfile.gettempdir()) / f"adfwi_batch_{os.getuid()}_{uuid}.lock"
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    table = read_yaml(args.jobs)
    fields(table, ("gpu_uuids", "jobs"), ("controls",))
    devices, pending = table["gpu_uuids"], table["jobs"]
    if (not isinstance(devices, list) or not 1 <= len(devices) <= 2
            or not all(isinstance(uuid, str) and uuid.startswith("GPU-")
                       and len(uuid) == 40 and all(c in "0123456789abcdef-" for c in uuid[4:])
                       for uuid in devices) or len(set(devices)) != len(devices)):
        parser.error("请指定一至两张不同的完整 NVIDIA GPU UUID")
    if not isinstance(pending, list) or not pending:
        parser.error("jobs 须为非空任务列表")
    outputs = set()
    for row in pending:
        fields(row, ("out", "config", "seed"), ("resume", "relay_from"))
        if ("resume" in row and "relay_from" in row) or type(row["seed"]) is not int:
            parser.error("resume 与 relay_from 互斥，且 seed 须为整数")
        output = resolve(row["out"])
        if output in outputs or output.exists():
            parser.error(f"任务输出重复或已存在：{output}")
        outputs.add(output)
        load_config(resolve(row["config"]), training=True)
        for key in ("resume", "relay_from"):
            if key in row and not resolve(row[key]).is_file():
                parser.error(f"任务源文件尚不存在：{row[key]}")

    if "controls" in table:
        from workflow.experiment_checks import verify_matrix
        verify_matrix(table["controls"], pending)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    running, results = {}, []
    with args.report.open("x", encoding="utf-8") as report:
        def record(**event):
            report.write(json.dumps(event, ensure_ascii=False) + "\n")
            report.flush()

        while pending or running:
            for uuid, (process, lock, path) in list(running.items()):
                code = process.poll()
                if code is not None:
                    record(out=path, gpu=uuid, state="exited", returncode=code)
                    results.append(code)
                    lock.close()
                    del running[uuid]
            idle = idle_gpus() if pending and len(running) < len(devices) else set()
            for uuid in devices:
                if not pending or uuid in running or uuid not in idle:
                    continue
                lock = gpu_lock(uuid)
                if lock is None:
                    continue
                row = pending.pop(0)
                path = str(resolve(row["out"]))
                command = [sys.executable, str(HERE / "launch_experiment.py"), "--out", path,
                           "--config", str(resolve(row["config"])), "--seed", str(row["seed"]),
                           "--", str(HERE / "cli/run_stage.py")]
                for key in ("resume", "relay_from"):
                    if key in row:
                        command.extend([f"--{key.replace('_', '-')}", str(resolve(row[key]))])
                try:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                    if "controls" in table:
                        env["ADFWI_ABLATION_CONTROLS"] = str(resolve(table["controls"]))
                    process = subprocess.Popen(command, cwd=REPO, env=env)
                except OSError as error:
                    record(out=path, gpu=uuid, state="launch_failed", error=str(error))
                    results.append(1)
                    lock.close()
                    continue
                running[uuid] = process, lock, path
                record(out=path, gpu=uuid, state="launched", pid=process.pid)
            if running:
                time.sleep(2)
            elif pending:
                for row in pending:
                    record(out=str(resolve(row["out"])), state="not_dispatched", reason="no_idle_gpu")
                results.append(1)
                break
    return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())
