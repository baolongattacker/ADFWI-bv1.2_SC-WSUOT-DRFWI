"""一次性启动验收：有限等待 s0_ws_v2_strip 通过 stage_0a_off6km 首步标定，核实独立会话与 GPU 1 UUID 后立即退出。"""

import ctypes
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage0_common import GPU_UUID, LOGS, RESULTS, RUNS, now  # noqa: E402


def wait_file(path, pid, timeout_s=60.0):
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"等待 {path} 超时")
        try:
            os.kill(pid, 0)
        except ProcessLookupError as exc:
            raise RuntimeError(f"进程 {pid} 在生成 {path} 前已退出") from exc
        time.sleep(0.5)


def main():
    pid = int((RESULTS / "launcher.pid").read_text(encoding="utf-8").strip())
    state_path = RESULTS / "run_state.json"
    wait_file(state_path, pid, timeout_s=60.0)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["pid"] == pid == state["session"] == os.getsid(pid), f"独立会话异常: {state}"
    assert state["gpu"]["device_uuid"] == GPU_UUID, f"GPU UUID 异常: {state['gpu']}"

    run_dir = RUNS / "s0_ws_v2_strip/stage0"
    wait_file(run_dir, pid, timeout_s=60.0)
    startup_path = run_dir / "startup.json"

    # 使用 inotify + pidfd 事件驱动等待 startup.json 原子发布（或进程异常退出）
    lib = ctypes.CDLL(None, use_errno=True)
    notify = lib.inotify_init1(0)
    pidfd = lib.syscall(434, pid, 0)  # SYS_pidfd_open on x86_64/arm64 Linux
    assert notify >= 0 and pidfd >= 0
    try:
        wd = lib.inotify_add_watch(notify, os.fsencode(run_dir), 128)  # IN_MOVED_TO
        assert wd >= 0
        deadline = time.monotonic() + 300.0
        while not startup_path.exists():
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("等待 s0_ws_v2_strip 首步标定超时 (300s)")
            ready = select.select([notify, pidfd], [], [], rem)[0]
            if pidfd in ready and not startup_path.exists():
                raise RuntimeError("后台进程在完成首步标定前退出")
            if notify in ready:
                os.read(notify, 4096)
    finally:
        os.close(notify)
        os.close(pidfd)

    startup = json.loads(startup_path.read_text(encoding="utf-8"))
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
        text=True,
    )
    os.kill(pid, 0)
    assert startup["healthy"] is True, f"首步健康检查失败: {startup}"
    assert startup["pid"] == pid and startup["uuid"] == GPU_UUID
    assert f"{pid}, {GPU_UUID}," in apps, f"未在 GPU 1 进程列表中看到 PID {pid}:\n{apps}"
    assert (run_dir / "artifacts/checkpoint.pt").stat().st_size > 0
    assert (run_dir / "report/metrics.jsonl").stat().st_size > 0
    assert (LOGS / "stage0_verify.log").stat().st_size > 0
    assert (LOGS / "s0_ws_v2_strip.log").stat().st_size > 0

    print(f"{now()} STARTUP CHECK PASSED!", flush=True)
    print(f"PID={pid} SID={os.getsid(pid)} GPU={GPU_UUID}", flush=True)
    print("GPU compute apps:\n" + apps.strip(), flush=True)
    print("startup.json:\n" + json.dumps(startup, indent=2), flush=True)


if __name__ == "__main__":
    main()
